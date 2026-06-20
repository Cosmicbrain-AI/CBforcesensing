"""NEXT training loop (paper Section 4, Table 3).

L2 regression of predicted free-space torque against measured motor torque on
contact-free data. AdamW, lr 1e-3, weight decay 1e-6, gradient clipping 1.0,
early stopping (patience 20, warmup 10, min delta 1e-5). The paper trains in
about 1 minute on a single RTX 3090.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    lr: float = 1e-3                   # Table 3
    weight_decay: float = 1e-6         # Table 3
    grad_clip: float = 1.0             # Table 3
    batch_size: int = 256
    max_epochs: int = 500
    val_fraction: float = 0.1
    # early stopping (Table 3)
    patience: int = 20
    warmup_epochs: int = 10
    min_delta: float = 1e-5
    device: str = "cpu"
    seed: int = 0


def train(model, windows, targets, cfg: TrainConfig):
    """Train a NEXT model. Returns (model, history) with per-epoch val losses."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, random_split

    from .dataset import torch_dataset

    torch.manual_seed(cfg.seed)
    ds = torch_dataset(windows, targets)
    n_val = max(1, int(len(ds) * cfg.val_fraction))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(
        ds, [n_train, n_val], generator=torch.Generator().manual_seed(cfg.seed)
    )
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size)

    model = model.to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.MSELoss()

    best_val, best_state, bad_epochs = float("inf"), None, 0
    history = {"train": [], "val": []}

    for epoch in range(cfg.max_epochs):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(cfg.device), yb.to(cfg.device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= n_train

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(cfg.device), yb.to(cfg.device)
                val_loss += loss_fn(model(xb), yb).item() * len(xb)
        val_loss /= n_val

        history["train"].append(tr_loss)
        history["val"].append(val_loss)

        # early stopping with warmup
        if epoch >= cfg.warmup_epochs:
            if best_val - val_loss > cfg.min_delta:
                best_val, bad_epochs = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    break
        else:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_val = val_loss

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val"] = best_val
    return model, history
