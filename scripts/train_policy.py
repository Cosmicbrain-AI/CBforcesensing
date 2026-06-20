#!/usr/bin/env python3
"""Train a behavior-cloning policy with FIRST up-sampling (paper Section 5, 6.2).

Requires your demonstration dataset wrapped with a get_batch(indices) ->
(obs, action_chunk) method and concatenated FIRST phase labels (from
label_phases.py). The flow-matching policy and training loop are provided; the
DINOv3 image encoder and dataset IO are the parts you wire to your data.

    python scripts/train_policy.py   # see README "Training a policy"
"""
raise SystemExit(
    "Wire your demo dataset + DINOv3 encoder, then call "
    "factr2.policy.train_bc.train_bc_with_first. See README."
)
