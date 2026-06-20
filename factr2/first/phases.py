"""Trajectory phase labeling for FIRST (paper Section 5, Eq. 7).

Given the binary contact indicator c_t, contact onsets, and the control
frequency F, every timestep is labeled:

    s_t = Contact       if c_t = 1
    s_t = Pre-Contact   if some onset t_onset has t_onset - F <= t < t_onset
    s_t = Free Space    otherwise

Pre-Contact is the one-second window before each contact onset (F timesteps at
control frequency F), the interval where precise alignment matters most. The
ablation (Table 2) finds up-sampling pre-contact is the single most useful
emphasis.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from .contact import ContactConfig, contact_from_torque


class Phase(IntEnum):
    FREE = 0
    PRE_CONTACT = 1
    CONTACT = 2


def label_phases(contact_indicator: np.ndarray, onsets: np.ndarray,
                 control_hz: int) -> np.ndarray:
    """Assign a Phase to each timestep (Eq. 7). control_hz = F = pre-contact window."""
    c = np.asarray(contact_indicator)
    T = len(c)
    F = int(control_hz)
    labels = np.full(T, Phase.FREE, dtype=np.int8)

    # pre-contact: the F steps before each onset (do this first)
    for onset in onsets:
        start = max(0, onset - F)
        labels[start:onset] = Phase.PRE_CONTACT

    # contact overrides pre-contact where they would overlap
    labels[c == 1] = Phase.CONTACT
    return labels


def label_from_torque(tau_ext: np.ndarray, control_hz: int,
                      cfg: ContactConfig = None) -> np.ndarray:
    """Full path: estimated external torque -> per-timestep phase labels."""
    cfg = cfg or ContactConfig()
    c, onsets = contact_from_torque(tau_ext, cfg)
    return label_phases(c, onsets, control_hz)


def phase_counts(labels: np.ndarray) -> dict:
    labels = np.asarray(labels)
    return {
        "free": int((labels == Phase.FREE).sum()),
        "pre_contact": int((labels == Phase.PRE_CONTACT).sum()),
        "contact": int((labels == Phase.CONTACT).sum()),
    }
