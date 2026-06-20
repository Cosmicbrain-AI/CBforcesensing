"""Model-based external-torque baselines (paper Appendix A.4).

FILIC (Eq. 9): subtract model-based inverse-dynamics free-space torque from the
measured motor torque,

    tau_ext = tau_m - ( M(q) qddot + C(q, qd) qd + g(q) )

Momentum disturbance observer (Eq. 10-11): estimate external torque from the
residual in generalized momentum p = M(q) qd, avoiding direct use of qddot, so
it is less sensitive to encoder noise:

    pdot_hat = tau_m - C qd - g + Mdot qd + tau_ext_hat
    tau_ext_hat = K_o (p - p_hat)

Both are reference baselines; NEXT beats them in the paper (Table 1, 5).
"""

from __future__ import annotations

import numpy as np

from .dynamics import DynamicsModel


def filic_external_torque(dyn: DynamicsModel, q, qd, qdd, tau_m) -> np.ndarray:
    """FILIC residual estimate (Eq. 9) for a single timestep or a batch.

    q, qd, qdd, tau_m: (n_joints,) or (T, n_joints).
    """
    q = np.atleast_2d(q)
    qd = np.atleast_2d(qd)
    qdd = np.atleast_2d(qdd)
    tau_m = np.atleast_2d(tau_m)
    out = np.zeros_like(tau_m, dtype=np.float64)
    for t in range(q.shape[0]):
        M = dyn.mass_matrix(q[t])
        C = dyn.coriolis(q[t], qd[t])
        g = dyn.gravity(q[t])
        tau_f = M @ qdd[t] + C @ qd[t] + g
        out[t] = tau_m[t] - tau_f
    return out.squeeze()


class MomentumObserver:
    """Momentum-based disturbance observer (Eq. 10-11).

    Discretized with explicit Euler. K_o is the observer gain (per joint).
    """

    def __init__(self, dyn: DynamicsModel, gain: float = 50.0, dt: float = 0.01):
        self.dyn = dyn
        self.Ko = gain
        self.dt = dt
        self._p_hat = None
        self._tau_ext = np.zeros(dyn.n_joints)

    def reset(self, q, qd) -> None:
        self._p_hat = self.dyn.mass_matrix(q) @ np.asarray(qd)
        self._tau_ext = np.zeros(self.dyn.n_joints)

    def step(self, q, qd, tau_m) -> np.ndarray:
        """Advance the observer one step, return external torque estimate."""
        q, qd, tau_m = np.asarray(q), np.asarray(qd), np.asarray(tau_m)
        M = self.dyn.mass_matrix(q)
        C = self.dyn.coriolis(q, qd)
        g = self.dyn.gravity(q)
        p = M @ qd
        if self._p_hat is None:
            self._p_hat = p.copy()
        # pdot_hat = tau_m - C qd - g + tau_ext_hat   (Mdot term folded into observer)
        p_hat_dot = tau_m - C @ qd - g + self._tau_ext
        self._p_hat = self._p_hat + self.dt * p_hat_dot
        self._tau_ext = self.Ko * (p - self._p_hat)
        return self._tau_ext.copy()

    def run(self, q, qd, tau_m) -> np.ndarray:
        """Run over a trajectory (T, n_joints) -> external torque (T, n_joints)."""
        q, qd, tau_m = np.atleast_2d(q), np.atleast_2d(qd), np.atleast_2d(tau_m)
        self.reset(q[0], qd[0])
        out = np.zeros_like(tau_m, dtype=np.float64)
        for t in range(q.shape[0]):
            out[t] = self.step(q[t], qd[t], tau_m[t])
        return out
