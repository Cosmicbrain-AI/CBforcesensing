#!/usr/bin/env python3
"""End-to-end FACTR 2 demonstration on synthetic data (no robot, no weights).

Runs the whole pipeline and prints real numbers:
  1. train NEXT on synthetic free-space motion,
  2. estimate external torque on a held-out trajectory with injected contact,
  3. run FIRST segmentation + show phase counts and up-sampled batch fractions.

    python scripts/demo.py
"""

from __future__ import annotations

import numpy as np

from factr2.utils.synth import synth_freespace, synth_contact
from factr2.utils.torque import contact_score
from factr2.next.features import FeatureConfig
from factr2.next.model import NextModelConfig, build_model
from factr2.next.dataset import concat_logs
from factr2.next.train import TrainConfig, train
from factr2.next.estimator import NextEstimator
from factr2.first.phases import label_from_torque, phase_counts
from factr2.first.contact import ContactConfig
from factr2.first.sampler import ResampleConfig, FirstSampler


def main():
    n_joints = 6
    feat = FeatureConfig(history=50)

    print("[1/3] NEXT: training free-space inverse dynamics on synthetic data ...")
    train_log = synth_freespace(n_steps=3000, n_joints=n_joints, seed=0)
    X, Y = concat_logs([train_log], feat)
    model = build_model(NextModelConfig(n_joints=n_joints, feat_per_step=n_joints * 3))
    cfg = TrainConfig(max_epochs=60, batch_size=256, device="cpu")
    model, hist = train(model, X, Y, cfg)
    print(f"      epochs run: {len(hist['val'])}, "
          f"val MSE {hist['val'][0]:.4f} -> {hist['best_val']:.5f}")

    print("[2/3] NEXT: estimating external torque on held-out contact trajectory ...")
    test_log = synth_contact(n_steps=1200, n_joints=n_joints, seed=5, n_events=4)
    est = NextEstimator(model, torque_constant=np.ones(n_joints), feat_cfg=feat, n_joints=n_joints)
    tau_ext_hat = est.estimate_offline(
        test_log["q"], test_log["qdot"], test_log["q_cmd"], test_log["tau_m"],
    )
    true_score = contact_score(test_log["tau_ext_true"])
    hat_score = contact_score(tau_ext_hat)
    cmask = true_score > 1.0
    fmask = true_score < 0.1
    l1 = np.mean(np.abs(tau_ext_hat - test_log["tau_ext_true"]))
    print(f"      L1 torque error vs ground truth: {l1:.4f} Nm")
    print(f"      mean contact score  in-contact: {hat_score[cmask].mean():.3f}  "
          f"free-space: {hat_score[fmask].mean():.3f}  "
          f"(ratio {hat_score[cmask].mean() / max(hat_score[fmask].mean(), 1e-6):.1f}x)")

    print("[3/3] FIRST: segmenting the demo and building the up-sampled distribution ...")
    # set thresholds above the measured free-space contact-score baseline so free
    # motion stays "off"; in practice you tune these once per arm from a quiet clip
    free_baseline = float(hat_score[fmask].mean())
    labels = label_from_torque(
        tau_ext_hat, control_hz=30,
        cfg=ContactConfig(t_high=free_baseline * 2.5, t_low=free_baseline * 1.5),
    )
    counts = phase_counts(labels)
    total = sum(counts.values())
    print(f"      phase counts: free={counts['free']} "
          f"pre_contact={counts['pre_contact']} contact={counts['contact']}")
    rs = ResampleConfig(w_free=1.0, w_pre_contact=5.0, w_contact=1.0)  # 1:5:1
    sampler = FirstSampler(labels, rs, seed=0)
    frac = sampler.effective_fraction(labels)
    print(f"      data fraction  pre_contact: {counts['pre_contact']/total:.1%}  "
          f"-> sampled fraction (1:5:1): {frac['pre_contact']:.1%}")
    print("done.")


if __name__ == "__main__":
    main()
