"""Run the localization-target experiment end to end.

    python experiments/02_localization_target/run_localization.py          # full
    python experiments/02_localization_target/run_localization.py --smoke  # 1 seed, 100 steps
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.train import TrainConfig, train, save_run

TOPOS = ["none", "linear", "circular", "full"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()

    seeds = [0] if a.smoke else [0, 1, 2, 3, 4]
    steps = 100 if a.smoke else 2000
    out = Path(a.out)

    for topo in TOPOS:
        print(f"\n=== {topo} ({len(seeds)} seeds, {steps} steps) ===", flush=True)
        for seed in seeds:
            cfg = TrainConfig(
                model="quantum", tag=topo, seed=seed, steps=steps,
                entanglement=topo, target="rss_localization",
                n_eval=2000 if a.smoke else 5000,
                n_final=1000 if a.smoke else 10000,
                eval_every=50,
            )
            res = train(cfg, verbose=True)
            save_run(res, out)


if __name__ == "__main__":
    main()
