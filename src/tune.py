"""Tiny hyper-parameter screen on held-out *dev* seeds (never the reporting seeds 0-4).

Usage: python -m src.tune --model quantum --lr-g 0.01 0.03 --lr-d 1e-3 --seeds 100 101 --steps 1000
Score = mean W1 over the last 20% of evaluation points (lower is better), averaged over seeds.
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np

from .train import TrainConfig, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="quantum")
    ap.add_argument("--lr-g", nargs="+", type=float, required=True)
    ap.add_argument("--lr-d", nargs="+", type=float, default=[1e-3])
    ap.add_argument("--seeds", nargs="+", type=int, default=[100, 101])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--g-hidden", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    a = ap.parse_args()
    for lr_g, lr_d in itertools.product(a.lr_g, a.lr_d):
        scores, covs = [], []
        for s in a.seeds:
            cfg = TrainConfig(model=a.model, seed=s, steps=a.steps, lr_g=lr_g, lr_d=lr_d,
                              g_hidden=a.g_hidden, batch_size=a.batch_size, eval_every=50)
            r = train(cfg, verbose=False)
            tail = max(1, len(r["w1"]) // 5)
            scores.append(float(np.mean(r["w1"][-tail:]))); covs.append(int(r["modes_covered"][-1]))
        print(f"{a.model} g_hidden={a.g_hidden} lr_g={lr_g:<7} lr_d={lr_d:<7} "
              f"tailW1/seed={np.round(scores, 3)} mean={np.mean(scores):.3f} modes_final={covs}", flush=True)


if __name__ == "__main__":
    main()