#!/usr/bin/env python3
"""Segment a demonstration into free / pre-contact / contact phases with FIRST.

Input .npz needs q, qdot, q_cmd, current (and torque_constant K). Loads a trained
NEXT checkpoint, estimates external torque, and writes phase labels.

    python scripts/label_phases.py --next next.pt --demo demo.npz --out labels.npy
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--next", required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--out", default="labels.npy")
    ap.add_argument("--control-hz", type=int, default=50)
    ap.add_argument("--t-high", type=float, default=2.0)
    ap.add_argument("--t-low", type=float, default=1.0)
    args = ap.parse_args()

    import torch
    from factr2.next.features import FeatureConfig
    from factr2.next.model import NextModelConfig, build_model
    from factr2.next.estimator import NextEstimator
    from factr2.first.phases import label_from_torque, phase_counts
    from factr2.first.contact import ContactConfig

    ckpt = torch.load(args.next, weights_only=False)
    n_joints = ckpt["n_joints"]
    feat = FeatureConfig(history=ckpt["history"])
    model = build_model(NextModelConfig(n_joints=n_joints, feat_per_step=n_joints * 3))
    model.load_state_dict(ckpt["state_dict"])

    d = np.load(args.demo)
    K = d["torque_constant"] if "torque_constant" in d else np.ones(n_joints)
    est = NextEstimator(model, torque_constant=K, feat_cfg=feat, n_joints=n_joints)
    tau_ext = est.estimate_offline(d["q"], d["qdot"], d["q_cmd"], d["current"] * K)
    labels = label_from_torque(tau_ext, args.control_hz,
                               ContactConfig(t_high=args.t_high, t_low=args.t_low))
    np.save(args.out, labels)
    print(f"saved {args.out}  phases: {phase_counts(labels)}")


if __name__ == "__main__":
    main()
