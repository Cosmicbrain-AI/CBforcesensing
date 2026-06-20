#!/usr/bin/env python3
"""Train NEXT on real free-space logs.

Expects a directory of .npz logs, each with arrays q, qdot, q_cmd, tau_m of shape
(T, n_joints). tau_m is the measured motor torque (K * I_m); on free-space data it
equals the free-space torque, which is the regression target.

    python scripts/train_next.py --logs path/to/freespace_logs --out next.pt
"""
import argparse, glob, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="dir of .npz free-space logs")
    ap.add_argument("--out", default="next.pt")
    ap.add_argument("--history", type=int, default=50)
    ap.add_argument("--n-joints", type=int, default=6)
    args = ap.parse_args()

    import torch
    from factr2.next.features import FeatureConfig
    from factr2.next.model import NextModelConfig, build_model
    from factr2.next.dataset import concat_logs
    from factr2.next.train import TrainConfig, train

    feat = FeatureConfig(history=args.history)
    logs = []
    for f in sorted(glob.glob(os.path.join(args.logs, "*.npz"))):
        d = np.load(f)
        logs.append({k: d[k] for k in ("q", "qdot", "q_cmd", "tau_m")})
    if not logs:
        raise SystemExit(f"no .npz logs found in {args.logs}")
    X, Y = concat_logs(logs, feat)
    print(f"training on {X.shape[0]} windows from {len(logs)} logs")

    model = build_model(NextModelConfig(n_joints=args.n_joints, feat_per_step=args.n_joints * 3))
    model, hist = train(model, X, Y, TrainConfig())
    torch.save({"state_dict": model.state_dict(), "n_joints": args.n_joints,
                "history": args.history}, args.out)
    print(f"saved {args.out}  best val MSE {hist['best_val']:.5f}")


if __name__ == "__main__":
    main()
