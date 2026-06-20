"""Contact detection for FIRST (paper Section 5, Eq. 6).

From the estimated external torque we form a scalar contact score
f_t = ||tau_ext_t||_1, then a binary contact indicator c_t with hysteresis to
avoid chattering at the threshold:

    c_t = 1            if f_t >= T_high
    c_t = 0            if f_t <= T_low
    c_t = c_{t-1}      otherwise

Contact onsets are the rising edges:

    T_onset = { t | c_{t-1} = 0, c_t = 1 }
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils.torque import contact_score


@dataclass
class ContactConfig:
    t_high: float = 2.0                # f_t >= T_high turns contact on
    t_low: float = 1.0                 # f_t <= T_low turns contact off


def hysteresis_contact(score: np.ndarray, cfg: ContactConfig) -> np.ndarray:
    """Binary contact indicator c_t (T,) from a contact score (T,) with hysteresis."""
    score = np.asarray(score)
    c = np.zeros(len(score), dtype=np.int8)
    prev = 0
    for t, f in enumerate(score):
        if f >= cfg.t_high:
            prev = 1
        elif f <= cfg.t_low:
            prev = 0
        # else retain prev
        c[t] = prev
    return c


def contact_onsets(c: np.ndarray) -> np.ndarray:
    """Rising edges of the contact indicator (Eq. 6). Returns onset timestep indices."""
    c = np.asarray(c)
    prev = np.concatenate([[0], c[:-1]])
    return np.nonzero((prev == 0) & (c == 1))[0]


def contact_from_torque(tau_ext: np.ndarray, cfg: ContactConfig):
    """Convenience: tau_ext (T, n_joints) -> (contact_indicator (T,), onsets)."""
    score = contact_score(tau_ext)
    c = hysteresis_contact(score, cfg)
    return c, contact_onsets(c)
