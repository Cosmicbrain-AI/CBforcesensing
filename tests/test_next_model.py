"""NEXT model + training tests. Skipped automatically if torch is unavailable."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from factr2.utils.synth import synth_freespace, synth_contact
from factr2.next.features import FeatureConfig
from factr2.next.model import NextModelConfig, build_model
from factr2.next.dataset import concat_logs
from factr2.next.train import TrainConfig, train
from factr2.next.estimator import NextEstimator
from factr2.utils.torque import contact_score


def _small_setup(history=20, n_joints=6):
    feat = FeatureConfig(history=history)
    feat_per_step = n_joints * 3
    model = build_model(NextModelConfig(
        n_joints=n_joints, feat_per_step=feat_per_step,
        lstm_hidden=64, lstm_layers=2, head_hidden=128,
    ))
    return feat, model


def test_next_trains_and_reduces_loss():
    feat, model = _small_setup()
    data = synth_freespace(n_steps=1500, n_joints=6, seed=0)
    X, Y = concat_logs([data], feat)
    cfg = TrainConfig(max_epochs=25, batch_size=128, warmup_epochs=3, patience=8, device="cpu")
    model, hist = train(model, X, Y, cfg)
    # validation loss should drop substantially from the first epoch
    assert hist["val"][-1] < 0.5 * hist["val"][0]
    assert hist["best_val"] < 0.1


def test_next_recovers_injected_contact():
    feat, model = _small_setup()
    train_data = synth_freespace(n_steps=1500, n_joints=6, seed=0)
    X, Y = concat_logs([train_data], feat)
    cfg = TrainConfig(max_epochs=30, batch_size=128, warmup_epochs=3, patience=10, device="cpu")
    model, _ = train(model, X, Y, cfg)

    # held-out trajectory with injected contact; current encodes tau_m with K=1
    test_data = synth_contact(n_steps=800, n_joints=6, seed=5, n_events=3)
    est = NextEstimator(model, torque_constant=np.ones(6), feat_cfg=feat, n_joints=6)
    tau_ext_hat = est.estimate_offline(
        test_data["q"], test_data["qdot"], test_data["q_cmd"], test_data["tau_m"],
    )
    # contact score should be high where contact was injected and low elsewhere
    true_score = contact_score(test_data["tau_ext_true"])
    hat_score = contact_score(tau_ext_hat)
    contact_mask = true_score > 1.0
    free_mask = true_score < 0.1
    assert hat_score[contact_mask].mean() > 3 * hat_score[free_mask].mean()
