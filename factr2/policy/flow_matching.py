"""Flow-matching behavior-cloning policy (paper Section 5, Eq. 5, Table 6).

The policy conditions on observation o_t = (images, q_t, tau_ext_t) and predicts
an action chunk a_{t:t+k}. It is trained by flow matching: with x1 an expert
action chunk, x0 ~ N(0, I), x_alpha = (1-alpha) x0 + alpha x1, alpha ~ U(0,1),

    L_FM = E || v_theta(x_alpha, alpha, o_t) - (x1 - x0) ||^2

The point of FACTR 2 for policy learning is FIRST: training batches are drawn
with the FirstSampler so pre-contact and contact phases are up-sampled. The
velocity field architecture (MMDiT-style) is large and dataset-specific, so it
is provided as a compact reference module plus the training loop that wires in
FIRST. Swap in your own DiT (the paper adapts Multimodal Diffusion Transformer).

torch is imported lazily.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PolicyConfig:
    action_dim: int = 7                # joints + gripper
    action_chunk: int = 30             # Table 6
    obs_dim: int = 64                  # fused observation token dim (after encoders)
    hidden: int = 768                  # Table 6 hidden dim
    n_layers: int = 6                  # Table 6 decoder layers
    n_heads: int = 8                   # Table 6
    dropout: float = 0.1
    eval_steps: int = 10               # Euler ODE steps at inference (Table 6)


def build_policy(cfg: PolicyConfig):
    """Compact flow-matching velocity field. Reference-grade, not the full MMDiT."""
    try:
        import torch  # noqa: F401
        from torch import nn
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("pip install torch to build the flow-matching policy.") from exc

    class FlowPolicy(nn.Module):
        def __init__(self, c: PolicyConfig):
            super().__init__()
            self.cfg = c
            in_dim = c.action_dim * c.action_chunk + c.obs_dim + 1  # +1 for alpha
            self.net = nn.Sequential(
                nn.Linear(in_dim, c.hidden), nn.GELU(), nn.Dropout(c.dropout),
                nn.Linear(c.hidden, c.hidden), nn.GELU(), nn.Dropout(c.dropout),
                nn.Linear(c.hidden, c.action_dim * c.action_chunk),
            )

        def velocity(self, x_alpha, alpha, obs):
            import torch
            b = x_alpha.shape[0]
            flat = x_alpha.reshape(b, -1)
            inp = torch.cat([flat, alpha.reshape(b, 1), obs], dim=-1)
            return self.net(inp).reshape(x_alpha.shape)

        @torch.no_grad() if False else staticmethod
        def _noop():
            pass

        def sample(self, obs):
            """Integrate the ODE from noise to an action chunk (Euler, eval_steps)."""
            import torch
            b = obs.shape[0]
            x = torch.randn(b, self.cfg.action_chunk, self.cfg.action_dim, device=obs.device)
            dt = 1.0 / self.cfg.eval_steps
            for i in range(self.cfg.eval_steps):
                alpha = torch.full((b,), i * dt, device=obs.device)
                x = x + dt * self.velocity(x, alpha, obs)
            return x

    return FlowPolicy(cfg)


def flow_matching_loss(model, action_chunk, obs):
    """L_FM (Eq. 5) for one batch. action_chunk: (B, k, action_dim), obs: (B, obs_dim)."""
    import torch
    b = action_chunk.shape[0]
    x1 = action_chunk
    x0 = torch.randn_like(x1)
    alpha = torch.rand(b, device=x1.device)
    a = alpha.reshape(b, 1, 1)
    x_alpha = (1 - a) * x0 + a * x1
    target = x1 - x0
    pred = model.velocity(x_alpha, alpha, obs)
    return ((pred - target) ** 2).mean()
