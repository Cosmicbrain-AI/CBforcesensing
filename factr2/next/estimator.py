"""NEXT deployment-time external torque estimator (paper Section 4, Figure 2).

At each control tick:
  1. read motor current I_m, convert tau_m = K * I_m,
  2. predict free-space torque tau_f_hat = f_theta(window) from the rolling buffer,
  3. external torque tau_ext_hat = tau_m - tau_f_hat.

The estimator wraps a trained torch model but exposes a numpy in / numpy out
interface so it drops into any control loop. Runs at ~568 Hz single-thread per
the paper; they deploy at 100 Hz.
"""

from __future__ import annotations

import numpy as np

from .features import FeatureConfig, RollingBuffer
from ..utils.torque import current_to_torque, external_torque


class NextEstimator:
    def __init__(self, model, torque_constant, feat_cfg: FeatureConfig, n_joints: int,
                 device: str = "cpu"):
        self.model = model
        self.K = np.asarray(torque_constant, dtype=np.float64)
        self.feat_cfg = feat_cfg
        self.device = device
        self.buffer = RollingBuffer(feat_cfg, n_joints)
        if model is not None:
            self.model.eval()

    def predict_free_space(self, window: np.ndarray) -> np.ndarray:
        """Run the model on a (1, H, F) window -> (n_joints,) free-space torque."""
        import torch
        with torch.no_grad():
            x = torch.as_tensor(window, dtype=torch.float32, device=self.device)
            return self.model(x).cpu().numpy().reshape(-1)

    def step(self, q, qdot, q_cmd, current) -> np.ndarray:
        """One online estimate. Push proprioception, return tau_ext_hat (n_joints,)."""
        self.buffer.push(q, qdot, q_cmd)
        tau_f_hat = self.predict_free_space(self.buffer.window())
        tau_m = current_to_torque(current, self.K)
        return external_torque(tau_m, tau_f_hat)

    def estimate_offline(self, q, qdot, q_cmd, current) -> np.ndarray:
        """Batch estimate over a full trajectory -> (T, n_joints) external torque.

        Used by FIRST to label demonstrations offline.
        """
        from .features import build_inputs
        windows = build_inputs(q, qdot, q_cmd, self.feat_cfg)
        import torch
        with torch.no_grad():
            x = torch.as_tensor(windows, dtype=torch.float32, device=self.device)
            tau_f_hat = self.model(x).cpu().numpy()
        tau_m = current_to_torque(current, self.K)
        return external_torque(tau_m, tau_f_hat)
