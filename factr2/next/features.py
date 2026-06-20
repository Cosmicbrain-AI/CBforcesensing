"""NEXT input features (paper Eq. 3, Appendix A.1, A.2).

The free-space inverse-dynamics model consumes a temporal history of
proprioception. Per the Table 4 ablation, the best input is

    x_i = [ q_{i-H:i}, qdot_{i-H:i}, dq_d_{i-H:i} ]

with history length H = 50, where dq_d = q_d - q is the tracking error between
commanded and measured joint position. NEXT uses a stateless sliding-window
formulation: the LSTM hidden state is reset per window, so we materialize
fixed-length windows here rather than carrying state across a whole trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FeatureConfig:
    history: int = 50                  # H, look-back window (Appendix A.2 best)
    use_velocity: bool = True          # include qdot
    use_tracking_error: bool = True    # include dq_d = q_d - q


def tracking_error(q: np.ndarray, q_cmd: np.ndarray) -> np.ndarray:
    """dq_d = q_d - q, the difference between commanded and measured joint position."""
    return np.asarray(q_cmd) - np.asarray(q)


def per_step_features(q, qdot, dq_d, cfg: FeatureConfig) -> np.ndarray:
    """Stack the enabled modalities for each timestep into (T, feat_per_step)."""
    parts = [np.asarray(q)]
    if cfg.use_velocity:
        parts.append(np.asarray(qdot))
    if cfg.use_tracking_error:
        parts.append(np.asarray(dq_d))
    return np.concatenate(parts, axis=-1)


def make_windows(per_step: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Turn a (T, F) per-step feature stream into (T, H, F) sliding windows.

    Window i ends at timestep i and looks back H steps. The first H-1 windows are
    left-padded by repeating the first frame, so every timestep gets a full window
    and the output length matches the input (online deployment friendly).
    """
    per_step = np.asarray(per_step, dtype=np.float64)
    T, F = per_step.shape
    H = cfg.history
    pad = np.repeat(per_step[:1], H - 1, axis=0)
    padded = np.concatenate([pad, per_step], axis=0)        # (T + H - 1, F)
    windows = np.stack([padded[i:i + H] for i in range(T)])  # (T, H, F)
    return windows


def build_inputs(q, qdot, q_cmd, cfg: FeatureConfig) -> np.ndarray:
    """Full feature pipeline: raw proprioception -> (T, H, F) windows."""
    dq_d = tracking_error(q, q_cmd)
    per_step = per_step_features(q, qdot, dq_d, cfg)
    return make_windows(per_step, cfg)


class RollingBuffer:
    """Online rolling buffer of the most recent H steps for deployment (Appendix A.1).

    Push raw proprioception each control tick, read the current (1, H, F) window
    to feed the estimator at up to ~568 Hz (paper measures 1.76 ms/forward).
    """

    def __init__(self, cfg: FeatureConfig, n_joints: int):
        self.cfg = cfg
        self.n_joints = n_joints
        feat = n_joints * (1 + int(cfg.use_velocity) + int(cfg.use_tracking_error))
        self._buf = np.zeros((cfg.history, feat), dtype=np.float64)
        self._filled = False

    def push(self, q, qdot, q_cmd) -> None:
        dq_d = tracking_error(q, q_cmd)
        step = per_step_features(q, qdot, dq_d, self.cfg).reshape(-1)
        if not self._filled:
            self._buf[:] = step                 # warm-fill on first sample
            self._filled = True
        else:
            self._buf = np.roll(self._buf, -1, axis=0)
            self._buf[-1] = step

    def window(self) -> np.ndarray:
        """Return the current (1, H, F) window for a single forward pass."""
        return self._buf[None].copy()
