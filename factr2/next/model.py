"""NEXT free-space inverse-dynamics model (paper Section 4, Table 3).

A stateless sliding-window LSTM that maps a proprioceptive history window to the
free-space motor torque tau_f. At deployment external torque is the residual
tau_ext = tau_m - tau_f_hat (see estimator.py).

Architecture (Table 3): 2-layer LSTM, hidden size 128, then a 2-layer MLP head
with hidden size 256, dropout 0.1. Trained with MSE.

torch is imported lazily so the rest of the package (features, FIRST, baselines)
stays import-light and testable without a deep-learning stack.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NextModelConfig:
    n_joints: int = 6                  # output dim = number of joints
    feat_per_step: int = 18            # input dim per step (e.g. 6*3 for q,qdot,dq_d)
    lstm_hidden: int = 128             # Table 3
    lstm_layers: int = 2               # Table 3
    head_hidden: int = 256             # Table 3
    dropout: float = 0.1               # Table 3


def build_model(cfg: NextModelConfig):
    """Construct the NEXT torch module. Raises a clear error if torch is missing."""
    try:
        import torch  # noqa: F401
        from torch import nn
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "PyTorch is required for the NEXT model. Install it with "
            "'pip install torch' (CPU is fine for training; the paper uses a "
            "single RTX 3090 for ~1 minute)."
        ) from exc

    class NextFSID(nn.Module):
        """Free-space inverse dynamics: (B, H, F) proprio window -> (B, n_joints) torque."""

        def __init__(self, c: NextModelConfig):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=c.feat_per_step,
                hidden_size=c.lstm_hidden,
                num_layers=c.lstm_layers,
                batch_first=True,
                dropout=c.dropout if c.lstm_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Linear(c.lstm_hidden, c.head_hidden),
                nn.ReLU(),
                nn.Dropout(c.dropout),
                nn.Linear(c.head_hidden, c.n_joints),
            )

        def forward(self, x):
            # stateless: fresh zero hidden state each call, use last timestep output
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    return NextFSID(cfg)
