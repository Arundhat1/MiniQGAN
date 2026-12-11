"""Barren-plateau diagnostics: summarise gradient-variance scans with bootstrap confidence intervals.

Reads results/static_bp_n.json and results/static_bp_depth.json (from static_analysis.py).

Model:  Var[dC/dtheta]  ~  A * 2^(s*n)   =>   log2 Var = log2 A + s*n.
    s = 0   no concentration with qubit number
    s = -1  variance halves per added qubit (the generic 2-design / Haar scaling ~ 2^-n)
A barren plateau is an *asymptotic* statement (exponential decay as n grows); with n <= 8 and
fixed shallow depth we can only report the fitted rate and its uncertainty.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
TOPOS = ["none", "linear", "circular", "full"]
COLORS = {"none": "#E69F00", "linear": "#56B4E9", "circular": "#0072B2", "full": "#D55E00"}
rng = np.random.default_rng(0)
B = 2000


def boot_var_ci(x, reps=B):
    x = np.asarray(x); v = [np.var(rng.choice(x, len(x)), ddof=1) for _ in range(reps)]
    return np.percentile(v, [2.5, 97.5])


def slope_ci(samples_by_n, ns):
    """Point estimate and bootstrap 95% CI of the slope of log2 Var vs n."""
    est = np.polyfit(ns, [np.log2(np.var(samples_by_n[n], ddof=1)) for n in ns], 1)[0]
    bs = []
    for _ in range(B):
        ly = [np.log2(np.var(rng.choice(samples_by_n[n], len(samples_by_n[n])), ddof=1)) for n in ns]
        bs.append(np.polyfit(ns, ly, 1)[0])
    return float(est), *map(float, np.percentile(bs, [2.5, 97.5]))


bn = json.load(open(RES / "static_bp_n.json")); bd = json.load(open(RES / "static_bp_depth.json"))
meta_n, meta_d = bn.pop("_meta"), bd.pop("_meta")
ext_path = RES / "static_bp_n_ext.json"
meta_e = None
if ext_path.exists():
    ext = json.load(open(ext_path)); meta_e = ext.pop("_meta")
    for _t in ext:
        bn[_t].update(ext[_t])
nsT = lambda topo: sorted(int(k.split("_")[0]) for k in bn[topo] if k.endswith("_3"))

ns_all = [n for n in sorted({int(k.split("_")[0]) for k in bn["none"]})]
Ls = sorted({int(k.split("_")[1]) for k in bd["none"]})
lines = [f"### Gradient variance at random initialisation (init U[-π,π], probe θ[0,0,0]; "
         f"{meta_n['n_init']} inits per qubit-count point, {meta_d['n_init']} per depth point; bootstrap {B} resamples)", "",
         "#### (a) Variance vs number of qubits n, depth fixed at 3 entangling blocks", "",
         "Fitted slope s of log2 Var vs n (Var multiplies by 2^s per added qubit; s = −1 would be Haar-like 2^-n). 95% bootstrap CI.", "",
         "| Topology | cost | s (n = 2–8) | 95% CI | s (n = 4–8) | 95% CI |", "|---|---|---|---|---|---|"]
summary = {}
for topo in TOPOS:
    for cost in ("local", "global"):
        smp = {n: bn[topo][f"{n}_3"][cost]["probe_samples"] for n in ns_all}
        a = slope_ci(smp, ns_all); b = slope_ci(smp, [n for n in ns_all if n >= 4])
        summary[f"{topo}_{cost}"] = dict(slope_all=a, slope_4_8=b)
        lines.append(f"| {topo} | {cost} | {a[0]:+.2f} | [{a[1]:+.2f}, {a[2]:+.2f}] | {b[0]:+.2f} | [{b[1]:+.2f}, {b[2]:+.2f}] |")
lines += ["", "Variance values (local cost ⟨Z₀⟩), point estimate [95% CI]:", "",
          "| Topology | " + " | ".join(f"n={n}" for n in ns_all) + " |", "|---|" + "---|" * len(ns_all)]
for topo in TOPOS:
    row = []
    for n in ns_all:
        s = bn[topo][f"{n}_3"]["local"]["probe_samples"]; lo, hi = boot_var_ci(s)
        row.append(f"{np.var(s, ddof=1):.2e} [{lo:.1e}, {hi:.1e}]")
    lines.append(f"| {topo} | " + " | ".join(row) + " |")

if meta_e:
    lines += ["", f"#### (c) Extension to n = 9, 10 (circular and full only; {meta_e['n_init']} inits per added point; depth 3)", "",
              "Does the local-cost decay saturate (light-cone limited, as `linear` does) or continue?", "",
              "| Topology | cost | s (n = 2–10) | 95% CI | s (n = 6–10) | 95% CI |", "|---|---|---|---|---|---|"]
    for topo in ("circular", "full"):
        for cost in ("local", "global"):
            ns = nsT(topo); smp = {n: bn[topo][f"{n}_3"][cost]["probe_samples"] for n in ns}
            a = slope_ci(smp, ns); b = slope_ci(smp, [n for n in ns if n >= 6])
            summary[f"{topo}_{cost}_ext"] = dict(slope_2_10=a, slope_6_10=b)
            lines.append(f"| {topo} | {cost} | {a[0]:+.2f} | [{a[1]:+.2f}, {a[2]:+.2f}] | {b[0]:+.2f} | [{b[1]:+.2f}, {b[2]:+.2f}] |")
lines += ["", "#### (d) Robustness: slope of log2(mean over inits of the mean squared gradient over ALL parameters) vs n (n = 2–8, point estimates)", "",
          "| Topology | local | global |", "|---|---|---|"]
for topo in TOPOS:
    row = []
    for cost in ("local", "global"):
        ys = [np.log2(bn[topo][f"{n}_3"][cost]["mean_sq_grad"]) for n in ns_all]
        row.append(f"{np.polyfit(ns_all, ys, 1)[0]:+.2f}")
    lines.append(f"| {topo} | {row[0]} | {row[1]} |")

lines += ["", "#### (b) Variance vs depth (entangling blocks L), n = 6", "",
          "| Topology | cost | " + " | ".join(f"L={d}" for d in Ls) + " |", "|---|---|" + "---|" * len(Ls)]
for topo in TOPOS:
    for cost in ("local", "global"):
        row = []
        for d in Ls:
            s = bd[topo][f"6_{d}"][cost]["probe_samples"]; lo, hi = boot_var_ci(s)
            row.append(f"{np.var(s, ddof=1):.1e} [{lo:.0e}, {hi:.0e}]")
        lines.append(f"| {topo} | {cost} | " + " | ".join(row) + " |")
text = "\n".join(lines); (RES / "bp_summary.md").write_text(text + "\n"); print(text)
json.dump(summary, open(RES / "bp_slopes.json", "w"), indent=2)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for j, cost in enumerate(("local", "global")):
    ax = axes[0, j]
    for topo in TOPOS:
        nn = nsT(topo)
        v = np.array([np.var(bn[topo][f"{n}_3"][cost]["probe_samples"], ddof=1) for n in nn])
        ci = np.array([boot_var_ci(bn[topo][f"{n}_3"][cost]["probe_samples"], 500) for n in nn])
        ax.errorbar(nn, v, yerr=[v - ci[:, 0], ci[:, 1] - v], color=COLORS[topo], marker="o", capsize=3, label=topo)
    v0 = np.var(bn["full"][f"2_3"][cost]["probe_samples"], ddof=1)
    ax.plot(range(2, 11), v0 * 2.0 ** (-(np.arange(2, 11) - 2)), "k:", lw=1, label=r"$\propto 2^{-n}$ reference")
    ax.set_yscale("log"); ax.set_xlabel("qubits n (3 entangling blocks)"); ax.set_ylabel(r"Var[$\partial C/\partial\theta_{0,0,0}$]")
    ax.set_title(f"{cost} cost vs qubit number"); ax.legend(fontsize=8)
    ax = axes[1, j]
    for topo in TOPOS:
        v = np.array([np.var(bd[topo][f"6_{d}"][cost]["probe_samples"], ddof=1) for d in Ls])
        ci = np.array([boot_var_ci(bd[topo][f"6_{d}"][cost]["probe_samples"], 500) for d in Ls])
        ax.errorbar(Ls, v, yerr=[v - ci[:, 0], ci[:, 1] - v], color=COLORS[topo], marker="o", capsize=3, label=topo)
    ax.set_yscale("log"); ax.set_xlabel("entangling blocks L (n = 6)"); ax.set_ylabel(r"Var[$\partial C/\partial\theta_{0,0,0}$]")
    ax.set_title(f"{cost} cost vs depth"); ax.legend(fontsize=8)
fig.suptitle("Gradient variance at random initialisation (bars: 95% bootstrap CI)", y=1.0)
fig.tight_layout(); fig.savefig(FIG / "barren_plateau_diagnostics.png", dpi=140, bbox_inches="tight")