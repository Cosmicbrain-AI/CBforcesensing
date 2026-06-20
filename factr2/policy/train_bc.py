"""Behavior-cloning training with FIRST re-sampling (paper Section 5, 6.2, Table 6).

This is where FIRST plugs into policy learning: instead of uniform minibatches,
indices are drawn from the FirstSampler so pre-contact and contact phases appear
more often. Everything else (flow-matching loss, optimizer) is standard.

The dataset is abstracted: supply a `get_item(idx) -> (obs, action_chunk)` and a
flat array of phase labels aligned to the dataset index space (from
first.phases.label_from_torque on each demo, concatenated).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..first.sampler import FirstSampler, ResampleConfig
from .flow_matching import flow_matching_loss


@dataclass
class BCTrainConfig:
    lr: float = 3e-4                   # Table 6
    weight_decay: float = 0.05         # Table 6
    betas: tuple = (0.9, 0.95)         # Table 6
    batch_size: int = 128              # Table 6
    epochs: int = 20                   # Table 6 (15-20)
    steps_per_epoch: int = 1000
    warmup_steps: int = 500            # Table 6
    device: str = "cpu"
    seed: int = 0


def train_bc_with_first(model, dataset, phase_labels, resample_cfg: ResampleConfig,
                        cfg: BCTrainConfig):
    """Train a flow-matching policy using FIRST re-sampling.

    dataset: object with __len__ and get_batch(indices) -> (obs (B, obs_dim),
             actions (B, k, action_dim)) as torch tensors.
    phase_labels: (N,) phase labels aligned to dataset indices.
    """
    import torch

    sampler = FirstSampler(phase_labels, resample_cfg, seed=cfg.seed)
    model = model.to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay, betas=cfg.betas)

    global_step = 0
    history = {"loss": []}
    for _epoch in range(cfg.epochs):
        for _ in range(cfg.steps_per_epoch):
            idx = sampler.sample(cfg.batch_size)
            obs, actions = dataset.get_batch(idx)
            obs, actions = obs.to(cfg.device), actions.to(cfg.device)

            # linear LR warmup
            if global_step < cfg.warmup_steps:
                for grp in opt.param_groups:
                    grp["lr"] = cfg.lr * (global_step + 1) / cfg.warmup_steps

            opt.zero_grad()
            loss = flow_matching_loss(model, actions, obs)
            loss.backward()
            opt.step()
            history["loss"].append(float(loss.item()))
            global_step += 1
    return model, history
