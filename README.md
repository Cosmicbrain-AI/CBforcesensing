# FACTR 2 (reimplementation)

[![ci](https://github.com/OWNER/factr2/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/factr2/actions/workflows/ci.yml)

> Replace `OWNER` in this badge and in `CITATION.cff` with your GitHub username or org once the remote exists.

A working reimplementation of **"FACTR 2: Learning External Force Sensing for Commodity Robot Arms Improves Policy Learning"** (Oh, Liu, Tao, Han, Shaw, Funabashi, Salakhutdinov, Pathak. CMU / Waseda, arXiv:2606.12406). Two components:

- **NEXT** (Neural External Torque Estimation): learns free-space inverse dynamics from ~10 minutes of contact-free motion, then estimates external joint torque as the residual against measured motor torque. No force sensors, no system identification.
- **FIRST** (Force-Informed Re-Sampling Training): uses the NEXT torque signal to label demonstrations into free / pre-contact / contact phases and up-samples the contact-relevant phases during behavior cloning.

Unlike a paper that leans on a stack of giant pretrained models, FACTR 2's core is small and fully specified, so this repo actually runs end to end. NEXT trains and produces external-torque estimates today; FIRST segments and re-samples today. The demo below trains NEXT on synthetic data and recovers injected contact, with no robot and no downloaded weights.

## What runs today

```bash
pip install -r requirements.txt
pip install -e .
pytest -q                  # 18 tests; the numpy core plus two that actually train NEXT
python scripts/demo.py     # full pipeline on synthetic data, prints real numbers
```

Representative demo output (synthetic data, CPU, under a minute):

```
[1/3] NEXT: training free-space inverse dynamics ...
      val MSE 0.467 -> 0.0007
[2/3] NEXT: estimating external torque on held-out contact trajectory ...
      L1 torque error vs ground truth: 0.35 Nm
      mean contact score  in-contact: 12.6  free-space: 2.1  (ratio 6.0x)
[3/3] FIRST: segmenting + building the up-sampled distribution ...
      phase counts: free=915 pre_contact=60 contact=225
      data fraction pre_contact: 5.0%  -> sampled fraction (1:5:1): 20.8%
```

## Status at a glance

| Component | Status |
|---|---|
| NEXT features, rolling buffer (Eq. 3) | implemented, tested |
| NEXT LSTM model + training with early stopping (Table 3) | implemented, trains and converges |
| NEXT deployment estimator (residual, Fig. 2) | implemented, recovers contact on held-out data |
| FIRST contact detection + hysteresis + onsets (Eq. 6) | implemented, tested |
| FIRST phase labeling free / pre-contact / contact (Eq. 7) | implemented, tested |
| FIRST weighted re-sampling (Table 8) | implemented, tested |
| Force-feedback teleop law (Eq. 8) | implemented |
| Flow-matching policy + FIRST-integrated BC training (Eq. 5, Table 6) | implemented (compact velocity field; swap in MMDiT for full scale) |
| FILIC + momentum disturbance-observer baselines (Eq. 9-11) | implemented, tested (with mock dynamics) |
| Robot driver (current readout), DINOv3 encoder, dynamics URDF/MJCF | adapters; you supply hardware / weights / model |

## Architecture

```
factr2/
  utils/torque.py        K*I_m current->torque, residual, L1 contact score
  utils/synth.py         synthetic free-space + injected-contact data for tests/demo
  next/                  NEXT: Neural External Torque Estimation
    features.py          [q, qdot, dq_d] history windows (Eq. 3) + online RollingBuffer
    model.py             2-layer LSTM + 2-layer MLP head (Table 3)
    dataset.py           assemble free-space logs into (windows, targets)
    train.py             AdamW + grad clip + early stopping (Table 3)
    estimator.py         tau_ext = tau_m - f_theta(window); offline + online
  first/                 FIRST: Force-Informed Re-Sampling Training
    contact.py           contact score, hysteresis indicator, onsets (Eq. 6)
    phases.py            free / pre-contact / contact labeling (Eq. 7)
    sampler.py           weighted re-sampling distribution p_t (Table 8)
  teleop/feedback.py     bilateral force feedback tau_fb = K_fp * tau_ext (Eq. 8)
  policy/                behavior cloning
    flow_matching.py     flow-matching velocity field + L_FM (Eq. 5)
    encoders.py          DINOv3 image adapter + proprio/force token MLPs (App. B)
    train_bc.py          BC loop that draws batches from the FIRST sampler
  baselines/             model-based external-torque baselines (App. A.4)
    dynamics.py          Pinocchio / MuJoCo adapters + analytic mock
    disturbance.py       FILIC residual (Eq. 9), momentum observer (Eq. 10-11)
```

## Pipeline

1. Collect ~10 min of contact-free motion (`scripts/collect_freespace.py` for the Appendix A.3 coverage procedure), logging `q, qdot, q_cmd, motor current` at 100 Hz.
2. Train NEXT: `python scripts/train_next.py --logs <dir> --out next.pt`.
3. Estimate / segment: `python scripts/label_phases.py --next next.pt --demo <demo.npz> --out labels.npy`.
4. Force-feedback teleop: feed `NextEstimator` into `teleop.ForceFeedbackTeleop` and apply `tau_fb` on your leader arm.
5. Train a policy with FIRST: wrap your demo dataset, concatenate per-demo phase labels, and call `factr2.policy.train_bc.train_bc_with_first`.

## Dependencies and adapters

NEXT and FIRST need only numpy and torch. The remaining external pieces are isolated behind adapters and only needed for specific paths:

| Dependency | Used for | Repo |
|---|---|---|
| PyTorch | NEXT model, flow-matching policy | pytorch.org |
| Pinocchio or MuJoCo | FILIC / observer baselines dynamics | stack-of-tasks/pinocchio, google-deepmind/mujoco |
| DINOv3 | BC policy image encoder | facebookresearch/dinov3 |
| AgileX Piper URDF | Piper dynamics model | agilexrobotics/agx_arm_urdf |

Related upstream from the same group: FACTR Hardware (JasonJZLiu/FACTR_Hardware), FACTR Teleop (JasonJZLiu/FACTR_Teleop), FACTR training (RaindragonD/factr), and GELLO (wuphilipp/gello_software) for the leader-follower teleop base.

## What still needs your hardware

Three things are inherently yours and cannot be bundled: a robot driver that exposes joint current and accepts torque commands (for live teleop), a URDF/MJCF if you want to run the model-based baselines, and DINOv3 weights plus your demonstration dataset for full policy training. The NEXT estimator and FIRST re-sampling themselves are complete.

## Mapping to the paper

- Eq. 2-3 (residual estimate, input features): `next/estimator.py`, `next/features.py`
- Eq. 4 (MSE training), Table 3 (architecture/hparams): `next/train.py`, `next/model.py`, `configs/next.yaml`
- Eq. 6 (hysteresis contact + onsets): `first/contact.py`
- Eq. 7 (phase labeling): `first/phases.py`
- Table 8 (re-sampling ratios), Appendix D.4 (magnitude): `first/sampler.py`, `configs/first.yaml`
- Eq. 5 (flow matching), Table 6 (policy): `policy/flow_matching.py`, `policy/train_bc.py`, `configs/policy.yaml`
- Eq. 8 (feedback law), Appendix A.5: `teleop/feedback.py`
- Eq. 9-11 (FILIC, momentum observer): `baselines/disturbance.py`

## Citation

```
@article{oh2026factr2,
  title   = {FACTR 2: Learning External Force Sensing for Commodity Robot Arms Improves Policy Learning},
  author  = {Oh, Steven and Liu, Jason Jingzhou and Tao, Tony and Han, Philip and
             Shaw, Kenneth and Funabashi, Satoshi and Salakhutdinov, Ruslan and Pathak, Deepak},
  journal = {arXiv preprint arXiv:2606.12406},
  year    = {2026}
}
```

Independent reimplementation, not affiliated with or endorsed by the authors.
