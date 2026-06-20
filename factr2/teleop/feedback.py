"""Force-feedback teleoperation (paper Section 6.1, Eq. 8, Appendix A.5).

Bilateral leader-follower teleop. External joint torque sensed (or estimated by
NEXT) on the follower is fed back to the leader arm:

    tau_feedback = K_fp * tau_ext

This is the FACTR Teleop control law. With NEXT, tau_ext comes from the learned
estimator instead of a dedicated joint-torque sensor, which is what lets it run
on non-sensorized low-cost arms (Piper, YAM).

This module is hardware-agnostic: it computes the feedback torque. Wire it to
your leader driver (FACTR_Teleop / GELLO style) to apply it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FeedbackConfig:
    gain: np.ndarray = None            # K_fp, scalar or per-joint
    scale_for_comfort: float = 1.0     # forces are often scaled down for comfort
    clip: float = None                 # optional per-joint magnitude clip (Nm)

    def __post_init__(self):
        if self.gain is None:
            self.gain = 0.5


def feedback_torque(tau_ext: np.ndarray, cfg: FeedbackConfig) -> np.ndarray:
    """tau_feedback = K_fp * tau_ext, with optional comfort scaling and clipping."""
    tau = np.asarray(tau_ext, dtype=np.float64) * np.asarray(cfg.gain) * cfg.scale_for_comfort
    if cfg.clip is not None:
        tau = np.clip(tau, -cfg.clip, cfg.clip)
    return tau


def position_position_feedback(q_leader, q_follower, gain) -> np.ndarray:
    """Baseline PP feedback: scale the leader-follower position difference (Appendix A.5)."""
    return np.asarray(gain) * (np.asarray(q_follower) - np.asarray(q_leader))


class ForceFeedbackTeleop:
    """Ties a NEXT estimator to the feedback law for a follower arm.

    estimator: a NextEstimator (or anything exposing .step(q, qd, q_cmd, current)
    -> tau_ext). Call tick() each control cycle with follower proprioception.
    """

    def __init__(self, estimator, cfg: FeedbackConfig):
        self.estimator = estimator
        self.cfg = cfg

    def tick(self, q, qd, q_cmd, current) -> np.ndarray:
        tau_ext = self.estimator.step(q, qd, q_cmd, current)
        return feedback_torque(tau_ext, self.cfg)
