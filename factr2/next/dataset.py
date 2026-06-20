"""Free-space training data for NEXT (paper Section 4, Appendix A.3).

D_free = {(x_i, tau_m,i)} collected from ~10 minutes of contact-free motion.
Because there is no external contact, measured motor torque equals free-space
torque, so tau_m is the regression target for tau_f.

Collection guidance (Appendix A.3): move each joint independently across its
range, then Cartesian-like multi-joint motions, then repeat slow and fast to
capture velocity-dependent dynamics. Can be teleoperated, motion-planned, or
replayed.

This module turns raw logged arrays into (windows, targets) ready for training.
torch is optional here: arrays are numpy; a thin Dataset wrapper is provided when
torch is available.
"""

from __future__ import annotations

import numpy as np

from .features import FeatureConfig, build_inputs


def assemble(q, qdot, q_cmd, tau_m, cfg: FeatureConfig):
    """Build (windows (T,H,F), targets (T,n_joints)) from one free-space log."""
    windows = build_inputs(q, qdot, q_cmd, cfg)
    targets = np.asarray(tau_m, dtype=np.float64)
    assert windows.shape[0] == targets.shape[0], "window/target length mismatch"
    return windows, targets


def concat_logs(logs: list[dict], cfg: FeatureConfig):
    """Concatenate multiple free-space logs into one training set.

    Each log is a dict with keys q, qdot, q_cmd, tau_m (each (T_k, n_joints)).
    """
    Xs, Ys = [], []
    for log in logs:
        w, y = assemble(log["q"], log["qdot"], log["q_cmd"], log["tau_m"], cfg)
        Xs.append(w)
        Ys.append(y)
    return np.concatenate(Xs, axis=0), np.concatenate(Ys, axis=0)


def torch_dataset(windows: np.ndarray, targets: np.ndarray):
    """Wrap arrays in a torch TensorDataset (lazy import)."""
    import torch
    from torch.utils.data import TensorDataset
    return TensorDataset(
        torch.as_tensor(windows, dtype=torch.float32),
        torch.as_tensor(targets, dtype=torch.float32),
    )
