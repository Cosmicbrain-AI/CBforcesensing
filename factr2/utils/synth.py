"""Synthetic robot data for tests and smoke runs.

Generates plausible free-space trajectories with a deterministic "true" free-space
torque function, plus optional injected contact events, so NEXT training, the
baselines, and FIRST segmentation can all be exercised without a real robot.
"""

from __future__ import annotations

import numpy as np


def synth_freespace(n_steps=3000, n_joints=6, seed=0):
    """Return a dict of q, qdot, q_cmd, tau_m for contact-free motion.

    The "free-space torque" is a smooth nonlinear function of q and qdot (a
    stand-in for inertia + gravity + friction), and tau_m equals it exactly since
    there is no contact. NEXT should be able to learn this mapping.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 60, n_steps)
    freqs = rng.uniform(0.1, 0.6, size=n_joints)
    phases = rng.uniform(0, 2 * np.pi, size=n_joints)
    amps = rng.uniform(0.5, 1.5, size=n_joints)
    q = amps * np.sin(2 * np.pi * freqs * t[:, None] + phases)
    qdot = amps * (2 * np.pi * freqs) * np.cos(2 * np.pi * freqs * t[:, None] + phases)
    q_cmd = q + rng.normal(0, 0.005, size=q.shape)         # small tracking error
    tau_f = _free_space_torque(q, qdot)
    tau_m = tau_f + rng.normal(0, 0.01, size=tau_f.shape)  # light sensor noise
    return {"q": q, "qdot": qdot, "q_cmd": q_cmd, "tau_m": tau_m, "tau_f": tau_f}


def synth_contact(n_steps=2000, n_joints=6, seed=1, n_events=4):
    """Free-space motion with injected contact bumps, plus ground-truth tau_ext."""
    rng = np.random.default_rng(seed)
    base = synth_freespace(n_steps, n_joints, seed)
    tau_ext = np.zeros((n_steps, n_joints))
    for _ in range(n_events):
        start = rng.integers(100, n_steps - 200)
        dur = rng.integers(50, 150)
        mag = rng.uniform(2, 6, size=n_joints) * (rng.random(n_joints) > 0.5)
        ramp = np.sin(np.linspace(0, np.pi, dur))[:, None]
        tau_ext[start:start + dur] += mag * ramp
    base["tau_m"] = base["tau_f"] + tau_ext + rng.normal(0, 0.01, size=tau_ext.shape)
    base["tau_ext_true"] = tau_ext
    return base


def _free_space_torque(q, qdot):
    # smooth, learnable: gravity-like sin term + velocity-damping term + coupling
    g = 1.2 * np.sin(q)
    damp = 0.15 * qdot
    coupling = 0.1 * np.sin(np.roll(q, 1, axis=-1)) * np.cos(q)
    return g + damp + coupling
