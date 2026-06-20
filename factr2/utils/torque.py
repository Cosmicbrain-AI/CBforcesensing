"""Motor-current and torque utilities (paper Section 3, Eq. 1-2).

Motor current is readily available on most arms and relates to motor torque
through a per-joint torque constant K:

    tau_m = K * I_m

NEXT then estimates external joint torque as the residual between measured motor
torque and a learned free-space torque prediction:

    tau_ext_hat = tau_m - tau_f_hat
"""

from __future__ import annotations

import numpy as np


def current_to_torque(current: np.ndarray, torque_constant: np.ndarray) -> np.ndarray:
    """tau_m = K * I_m, elementwise per joint.

    current: (..., n_joints) measured motor current (A).
    torque_constant: (n_joints,) per-joint K (Nm/A), from datasheet or a
        current-torque curve. See paper Limitations on K calibration.
    """
    return np.asarray(current) * np.asarray(torque_constant)


def external_torque(measured_motor_torque: np.ndarray, free_space_torque: np.ndarray) -> np.ndarray:
    """tau_ext = tau_m - tau_f. Works for measured tau_m and predicted tau_f_hat alike."""
    return np.asarray(measured_motor_torque) - np.asarray(free_space_torque)


def contact_score(tau_ext: np.ndarray) -> np.ndarray:
    """Scalar contact score f_t = ||tau_ext_t||_1 (paper Section 5).

    tau_ext: (T, n_joints) -> returns (T,).
    """
    return np.sum(np.abs(np.asarray(tau_ext)), axis=-1)
