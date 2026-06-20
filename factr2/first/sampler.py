"""Force-Informed Re-Sampling (paper Section 5, Table 8, Appendix D.7).

FIRST changes only the sampling distribution used to build training batches. Each
datapoint gets a phase-dependent weight, and is drawn with probability

    p_t = w(s_t) / sum_j w(s_j)

with w_PC, w_C > w_F. Per-task best ratios w_F : w_PC : w_C (Table 8) are
1 : 5 : 1 for most tasks and 1 : 3 : 3 for Cap Screwing. The up-sampling
magnitude ablation (Appendix D.4) peaks around m = 5.

Crucially this is weighted *sampling*, not weighted *regression*: the loss is
unchanged and only batch composition shifts. Appendix D.7 shows sampling is more
stable than reweighting the loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .phases import Phase


@dataclass
class ResampleConfig:
    w_free: float = 1.0
    w_pre_contact: float = 5.0         # Table 8 default (1 : 5 : 1)
    w_contact: float = 1.0

    @classmethod
    def cap_screwing(cls) -> "ResampleConfig":
        return cls(w_free=1.0, w_pre_contact=3.0, w_contact=3.0)  # 1 : 3 : 3

    @classmethod
    def from_ratio(cls, w_free: float, w_pc: float, w_c: float) -> "ResampleConfig":
        return cls(w_free=w_free, w_pre_contact=w_pc, w_contact=w_c)


def phase_weights(labels: np.ndarray, cfg: ResampleConfig) -> np.ndarray:
    """Map per-timestep phase labels to per-timestep weights w(s_t)."""
    labels = np.asarray(labels)
    w = np.full(len(labels), cfg.w_free, dtype=np.float64)
    w[labels == Phase.PRE_CONTACT] = cfg.w_pre_contact
    w[labels == Phase.CONTACT] = cfg.w_contact
    return w


def sampling_distribution(labels: np.ndarray, cfg: ResampleConfig) -> np.ndarray:
    """Normalized sampling probabilities p_t over the dataset."""
    w = phase_weights(labels, cfg)
    total = w.sum()
    if total <= 0:
        return np.full(len(w), 1.0 / len(w))
    return w / total


class FirstSampler:
    """Weighted index sampler for behavior-cloning batch construction.

    labels: concatenated phase labels across the whole demonstration dataset,
    aligned with the dataset's flat index space.
    """

    def __init__(self, labels: np.ndarray, cfg: ResampleConfig, seed: int = 0):
        self.p = sampling_distribution(labels, cfg)
        self.n = len(self.p)
        self.rng = np.random.default_rng(seed)

    def sample(self, batch_size: int) -> np.ndarray:
        """Draw a batch of dataset indices with replacement under p_t."""
        return self.rng.choice(self.n, size=batch_size, replace=True, p=self.p)

    def effective_fraction(self, labels: np.ndarray) -> dict:
        """Expected phase fractions in a sampled batch, for sanity checking."""
        labels = np.asarray(labels)
        return {
            "free": float(self.p[labels == Phase.FREE].sum()),
            "pre_contact": float(self.p[labels == Phase.PRE_CONTACT].sum()),
            "contact": float(self.p[labels == Phase.CONTACT].sum()),
        }
