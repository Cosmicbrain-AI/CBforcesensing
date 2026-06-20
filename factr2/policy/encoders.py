"""Observation encoders for the BC policy (paper Appendix B).

Each modality is tokenized before the policy: images via a DINOv3-Base encoder,
proprioception (joint positions, gripper width) and force (estimated external
joint torque from NEXT) via MLP projectors. Only the most recent observation is
used (no history at the policy, since NEXT already consumes history internally).

DINOv3 is an external dependency wired as an adapter; the MLP projectors are
small and defined here. torch is lazy-imported.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EncoderConfig:
    token_dim: int = 64
    proprio_dim: int = 7
    force_dim: int = 6
    image_feature_dim: int = 768       # DINOv3-Base output


class DinoV3Encoder:
    """DINOv3-Base image encoder adapter (facebookresearch/dinov3)."""

    def __init__(self, weights: str = "dinov3_vitb16", device: str = "cpu"):
        try:
            import torch  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("pip install torch and the dinov3 package to encode images.") from exc
        try:
            import dinov3  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "DINOv3 not installed. See github.com/facebookresearch/dinov3 for "
                "install and weights, then load the ViT-B/16 backbone here."
            ) from exc
        raise NotImplementedError(
            "Load the DINOv3-Base backbone for your install and return CLS/patch tokens."
        )


def build_token_projectors(cfg: EncoderConfig):
    """MLP projectors that map proprio and force vectors to policy tokens."""
    import torch  # noqa: F401
    from torch import nn

    proprio = nn.Sequential(nn.Linear(cfg.proprio_dim, cfg.token_dim), nn.GELU(),
                            nn.Linear(cfg.token_dim, cfg.token_dim))
    force = nn.Sequential(nn.Linear(cfg.force_dim, cfg.token_dim), nn.GELU(),
                          nn.Linear(cfg.token_dim, cfg.token_dim))
    return {"proprio": proprio, "force": force}
