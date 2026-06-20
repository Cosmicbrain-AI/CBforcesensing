"""Rigid-body dynamics models for the model-based baselines (paper Appendix A.4).

The FILIC and disturbance-observer baselines need the manipulator dynamics
terms M(q), C(q, qdot), g(q). FACTR uses Pinocchio; the paper's FILIC uses
MuJoCo inverse dynamics with parameters from system identification (Franka) or
the manufacturer URDF (Piper).

This file defines a DynamicsModel protocol plus adapters (Pinocchio, MuJoCo) and
an analytic mock so the observer math is testable without a robot model.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class DynamicsModel(Protocol):
    n_joints: int
    def mass_matrix(self, q: np.ndarray) -> np.ndarray: ...
    def coriolis(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray: ...   # C(q, qd) matrix
    def gravity(self, q: np.ndarray) -> np.ndarray: ...                    # g(q) vector


class PinocchioDynamics:
    """Pinocchio-backed dynamics from a URDF (FACTR uses Pinocchio)."""

    def __init__(self, urdf_path: str):
        try:
            import pinocchio as pin
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("pip install pin (Pinocchio) to use PinocchioDynamics.") from exc
        self._pin = pin
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.n_joints = self.model.nq

    def mass_matrix(self, q):
        return self._pin.crba(self.model, self.data, np.asarray(q))

    def coriolis(self, q, qd):
        return self._pin.computeCoriolisMatrix(self.model, self.data, np.asarray(q), np.asarray(qd))

    def gravity(self, q):
        return self._pin.computeGeneralizedGravity(self.model, self.data, np.asarray(q))


class MuJoCoDynamics:
    """MuJoCo-backed dynamics (paper's FILIC uses MuJoCo inverse dynamics)."""

    def __init__(self, mjcf_path: str):
        try:
            import mujoco
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("pip install mujoco to use MuJoCoDynamics.") from exc
        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(mjcf_path)
        self.data = mujoco.MjData(self.model)
        self.n_joints = self.model.nv

    def mass_matrix(self, q):
        self.data.qpos[:] = np.asarray(q)
        self._mj.mj_forward(self.model, self.data)
        M = np.zeros((self.model.nv, self.model.nv))
        self._mj.mj_fullM(self.model, M, self.data.qM)
        return M

    def gravity(self, q):
        self.data.qpos[:] = np.asarray(q)
        self.data.qvel[:] = 0
        self.data.qacc[:] = 0
        self._mj.mj_inverse(self.model, self.data)
        return self.data.qfrc_inverse.copy()

    def coriolis(self, q, qd):  # not separated in MuJoCo; use inverse-dynamics path instead
        raise NotImplementedError("Use MuJoCo mj_inverse for the full bias term directly.")


class AnalyticMockDynamics:
    """Simple diagonal-inertia + pendulum-gravity model for tests and smoke runs.

    Not physically faithful to any real arm, just a smooth, deterministic stand-in
    so the disturbance observer and FILIC residual math can be exercised.
    """

    def __init__(self, n_joints: int = 6, inertia: float = 0.5, g_scale: float = 1.0):
        self.n_joints = n_joints
        self.inertia = inertia
        self.g_scale = g_scale

    def mass_matrix(self, q):
        return np.eye(self.n_joints) * self.inertia

    def coriolis(self, q, qd):
        return np.zeros((self.n_joints, self.n_joints))

    def gravity(self, q):
        return self.g_scale * np.sin(np.asarray(q, dtype=np.float64))
