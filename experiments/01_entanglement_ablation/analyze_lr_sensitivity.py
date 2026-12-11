"""Sensitivity of the topology comparison to the generator learning rate (reported SEPARATELY from the primary table).

Protocol: for each topology, lr_G in {0.001, 0.002, 0.005} was screened on held-out dev seeds (100, 101),
1000 steps (results/lr_sensitivity/dev_screen.txt).  Topologies whose dev-optimum differs from the
protocol value 0.002 (none, full -> 0.005) were re-run on the reporting seeds 0-4 and are compared here,
seed by seed, with the protocol runs (same seeds => same theta_0, discriminator init and data stream).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
from analyze_training import T975_DF4, ms, run_metrics, signflip_p  # noqa: E402
from src.data import TARGETS  # noqa: E402
from src.evaluate import load_runs  # noqa: E402

target = TARGETS["bimodal"]; real = target.sample(10000, np.random.default_rng(54321))
base = load_runs(HERE / "results" / "bimodal"); tuned = load_runs(HERE / "results" / "lr_sensitivity" / "bimodal_tuned")
L = ["### lr_G sensitivity (bimodal target, 5 seeds, mean ± sample std)", "",
     "| Topology | lr_G | W1 ↓ | TV ↓ | modes covered (min) | paired ΔW1 vs lr_G=0.002 [95% CI] | seeds improved | p |", "|---|---|---|---|---|---|---|---|"]
out = {}
for t in ("none", "full"):
    a = [run_metrics(r, target, real) for r in base[t]]; b = [run_metrics(r, target, real) for r in tuned[t]]
    assert [r["config"]["seed"] for r in base[t]] == [r["config"]["seed"] for r in tuned[t]] == [0, 1, 2, 3, 4]
    assert all(r["config"]["lr_g"] == 0.005 for r in tuned[t]) and all(r["config"]["lr_g"] == 0.002 for r in base[t])
    wa, wb = np.array([x["w1"] for x in a]), np.array([x["w1"] for x in b])
    d = wb - wa; half = T975_DF4 * d.std(ddof=1) / np.sqrt(5)
    out[t] = dict(w1_protocol=wa.tolist(), w1_tuned=wb.tolist(), mean_diff=float(d.mean()), ci=[float(d.mean() - half), float(d.mean() + half)], p=signflip_p(d))
    L.append(f"| {t} | 0.002 (protocol) | {ms(wa)} | {ms([x['tv'] for x in a])} | {min(x['covered'] for x in a)} | – | – | – |")
    L.append(f"| {t} | 0.005 (dev-tuned) | {ms(wb)} | {ms([x['tv'] for x in b])} | {min(x['covered'] for x in b)} | {d.mean():+.3f} [{d.mean()-half:+.3f}, {d.mean()+half:+.3f}] | {int((d < 0).sum())}/5 | {signflip_p(d):.3f} |")
text = "\n".join(L); print(text)
(HERE / "results" / "lr_sensitivity" / "summary.md").write_text(text + "\n")
json.dump(out, open(HERE / "results" / "lr_sensitivity" / "summary.json", "w"), indent=2)