"""Aggregate, test and plot the entanglement-ablation training runs.

    python experiments/01_entanglement_ablation/analyze_training.py [--target bimodal|asymmetric]

Reads  results/<target>/<topology>_seed<k>.npz   (written by `python -m src.train`)
Writes results/summary_<target>.{md,json}, results/paired_<target>.md, figures/*.png

Conventions
-----------
* Final metrics: 10 000 final samples vs. a fixed 10 000-sample real set (same protocol as the
  baseline README).  Mean +- SAMPLE std (ddof=1) over seeds.
* Seeds are PAIRED across topologies (same theta_0, discriminator init, data stream), so
  differences are computed per seed.  With n = 5 seeds the exact two-sided sign-flip p-value
  cannot go below 2/32 = 0.0625; we therefore also report the t-based 95% CI of the paired
  difference, which shows which effect sizes the data can NOT exclude.
* Loss curves and gradient norms are descriptive only; distribution quality is judged by W1/TV.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.data import TARGETS, X_MAX, X_MIN  # noqa: E402
from src.evaluate import _smooth, compute_metrics, load_runs, reference_floors  # noqa: E402
from src.quantum_generator import QuantumGenerator  # noqa: E402

TOPOS = ["none", "linear", "circular", "full"]
COLORS = {"none": "#E69F00", "linear": "#56B4E9", "circular": "#0072B2", "full": "#D55E00"}
T975_DF4 = 2.7764451  # t quantile for a 95% two-sided CI with n = 5 seeds


def run_metrics(r: dict, target, real: np.ndarray) -> dict:
    m = compute_metrics(r["final_samples"], real, target)
    tail = max(1, len(r["w1"]) // 5)
    gn = r["g_grad_norm"]
    return dict(
        w1=m["w1"], tv=m["tv"], hq=m["hq_fraction"], covered=m["modes_covered"],
        w_mode0=float(m["mode_weights"][0]),
        w1_tail_mean=float(np.mean(r["w1"][-tail:])), w1_tail_std=float(np.std(r["w1"][-tail:])),
        g_loss=float(np.mean(r["g_loss"][-200:])), d_loss=float(np.mean(r["d_loss"][-200:])),
        gn_early=float(np.mean(gn[:100])), gn_late=float(np.mean(gn[-200:])),
        gn_median=float(np.median(gn)),
    )


def signflip_p(d: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value for mean(d) = 0."""
    d = np.asarray(d, float)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-15))


def ms(x) -> str:
    x = np.asarray(x, float)
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}"


def ms_sci(x) -> str:
    x = np.asarray(x, float)
    return f"{x.mean():.4f} ± {x.std(ddof=1):.4f}"


def analyse(target_name: str) -> None:
    res_dir, fig_dir = HERE / "results", HERE / "figures"
    fig_dir.mkdir(exist_ok=True)
    target = TARGETS[target_name]
    runs = load_runs(res_dir / target_name)
    topos = [t for t in TOPOS if t in runs]
    real = target.sample(10000, np.random.default_rng(54321))
    floors = reference_floors(target)

    per = {t: [run_metrics(r, target, real) for r in runs[t]] for t in topos}
    seeds = {t: [int(r["config"]["seed"]) for r in runs[t]] for t in topos}
    assert all(seeds[t] == [0, 1, 2, 3, 4] for t in topos), seeds
    col = lambda t, k: np.array([x[k] for x in per[t]])
    stats = {t: QuantumGenerator(topology=t).circuit_stats() for t in topos}

    # ------------------------------------------------------------------ tables
    L = [f"### Target: `{target_name}` — 5 seeds (0–4), 2000 steps, mean ± sample std (ddof=1)", "",
         "| Topology | CNOTs | Depth | Params | W1 ↓ | TV ↓ | high-quality ↑ | modes covered (min) | "
         "W1 std over last 20% ↓ |", "|---|---|---|---|---|---|---|---|---|"]
    for t in topos:
        L.append(f"| {t} | {stats[t]['cnot_count']} | {stats[t]['depth']} | {stats[t]['n_parameters']} | "
                 f"{ms(col(t,'w1'))} | {ms(col(t,'tv'))} | {ms(col(t,'hq'))} | {int(col(t,'covered').min())} | "
                 f"{ms(col(t,'w1_tail_std'))} |")
    L += ["", f"Floors — sampling noise: W1 {floors['sampling_floor']['w1']:.3f}, TV {floors['sampling_floor']['tv']:.3f}; "
          f"ideal 16-bin generator: W1 {floors['grid_floor']['w1']:.3f}, TV {floors['grid_floor']['tv']:.3f}.", "",
          "Mode-0 (left) weight, target " + f"{target.weights[0]:.2f}: " +
          "; ".join(f"{t} {ms(col(t,'w_mode0'))}" for t in topos), "",
          "#### Losses and generator gradient norms (descriptive only — NOT evidence of distribution quality)", "",
          "| Topology | G loss (last 200 steps) | D loss (last 200 steps) | ‖∇θ L_G‖ first 100 steps | ‖∇θ L_G‖ last 200 steps |",
          "|---|---|---|---|---|"]
    for t in topos:
        L.append(f"| {t} | {ms(col(t,'g_loss'))} | {ms(col(t,'d_loss'))} | {ms_sci(col(t,'gn_early'))} | {ms_sci(col(t,'gn_late'))} |")
    L += ["", "#### Per-seed final W1", "", "| Topology | s0 | s1 | s2 | s3 | s4 |", "|---|---|---|---|---|---|"]
    for t in topos:
        L.append(f"| {t} | " + " | ".join(f"{v:.3f}" for v in col(t, "w1")) + " |")
    (res_dir / f"summary_{target_name}.md").write_text("\n".join(L) + "\n")

    # ------------------------------------------------------- paired comparisons
    P = [f"### Paired (same-seed) differences, target `{target_name}`", "",
         "Δ = metric(A) − metric(B); negative Δ means A is better. CI = t-based 95% interval of the "
         "mean paired difference (n=5). p = exact two-sided sign-flip test (smallest possible: 0.0625). "
         "No multiple-comparison correction; treat as descriptive.", "",
         "| A vs B | metric | mean Δ | 95% CI | seeds where A better | p |", "|---|---|---|---|---|---|"]
    paired = {}
    for a, b in itertools.combinations(topos, 2):
        for k in ("w1", "tv"):
            d = col(a, k) - col(b, k)
            half = T975_DF4 * d.std(ddof=1) / np.sqrt(len(d))
            p = signflip_p(d)
            paired[f"{a}_vs_{b}_{k}"] = dict(mean=float(d.mean()), lo=float(d.mean() - half),
                                             hi=float(d.mean() + half), better=int((d < 0).sum()), p=p)
            P.append(f"| {a} vs {b} | {k.upper()} | {d.mean():+.3f} | [{d.mean()-half:+.3f}, {d.mean()+half:+.3f}] | "
                     f"{int((d < 0).sum())}/5 | {p:.3f} |")
    (res_dir / f"paired_{target_name}.md").write_text("\n".join(P) + "\n")
    json.dump(dict(target=target_name, circuit_stats=stats, floors=floors, paired=paired,
                   per_seed=per), open(res_dir / f"summary_{target_name}.json", "w"), indent=2, default=float)
    print("\n".join(L)); print(); print("\n".join(P))

    # ------------------------------------------------------------------- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = np.linspace(X_MIN, X_MAX, 800)
    pdf = np.gradient(target.cdf(xs), xs)
    bins = np.linspace(X_MIN, X_MAX, 33)

    fig, axes = plt.subplots(1, len(topos), figsize=(4.2 * len(topos), 3.6), sharey=True)
    for ax, t in zip(axes, topos):
        for r in runs[t]:
            h, e = np.histogram(r["final_samples"], bins=bins, density=True)
            ax.stairs(h, e, color=COLORS[t], alpha=0.6, lw=1.2)
        ax.plot(xs, pdf, "k--", lw=1.4, label="true density")
        ax.set_title(f"{t}  ({stats[t]['cnot_count']} CNOTs)\nall 5 seeds", fontsize=10)
        ax.set_xlabel("x"); ax.legend(fontsize=8)
    axes[0].set_ylabel("density")
    fig.suptitle(f"Generated vs true distribution — target: {target_name}", y=1.02)
    fig.tight_layout(); fig.savefig(fig_dir / f"distributions_{target_name}.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    for t in topos:
        for key, ax in zip(("g_loss", "d_loss"), axes[:2]):
            arr = np.stack([_smooth(r[key]) for r in runs[t]])
            ax.plot(arr.mean(0), color=COLORS[t], label=t); ax.fill_between(np.arange(arr.shape[1]), arr.min(0), arr.max(0), color=COLORS[t], alpha=0.12)
        for i, r in enumerate(runs[t]):
            axes[2].plot(r["eval_step"], r["w1"], color=COLORS[t], alpha=0.5, lw=1, label=t if i == 0 else None)
    for ax, ttl in zip(axes, ("Generator loss (50-step avg)", "Discriminator loss (50-step avg)", "W1 to real data, every seed")):
        ax.set_title(ttl); ax.set_xlabel("training step"); ax.legend(fontsize=8)
    axes[0].axhline(np.log(2), color="k", ls=":", lw=1); axes[1].axhline(np.log(2), color="k", ls=":", lw=1)
    fig.suptitle(f"Training curves (losses are descriptive; W1 is the quality measure) — {target_name}", y=1.02)
    fig.tight_layout(); fig.savefig(fig_dir / f"training_curves_{target_name}.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for t in topos:
        arr = np.stack([_smooth(r["g_grad_norm"]) for r in runs[t]])
        ax.plot(arr.mean(0), color=COLORS[t], label=t)
        ax.fill_between(np.arange(arr.shape[1]), arr.min(0), arr.max(0), color=COLORS[t], alpha=0.12)
    ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel(r"$\|\nabla_\theta L_G\|_2$ (50-step avg)")
    ax.set_title(f"Generator gradient norm during training — {target_name}\n(depends on the current discriminator; not a barren-plateau test)", fontsize=10)
    ax.legend(); fig.tight_layout(); fig.savefig(fig_dir / f"grad_norms_{target_name}.png", dpi=140); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, k in zip(axes, ("w1", "tv")):
        for i, t in enumerate(topos):
            v = col(t, k)
            ax.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, color=COLORS[t], s=28)
            ax.hlines(v.mean(), i - .25, i + .25, color=COLORS[t], lw=2)
        ax.axhline(floors["sampling_floor"][k], color="k", ls=":", lw=1, label="sampling floor")
        ax.axhline(floors["grid_floor"][k], color="k", ls="--", lw=1, label="16-bin grid floor")
        ax.set_xticks(range(len(topos))); ax.set_xticklabels(topos)
        ax.set_title(f"Final {k.upper()} per seed (lower is better)"); ax.legend(fontsize=8)
    fig.suptitle(f"target: {target_name}", y=1.02)
    fig.tight_layout(); fig.savefig(fig_dir / f"final_{target_name}.png", dpi=140, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", nargs="+", default=["bimodal", "asymmetric"])
    for tg in ap.parse_args().target:
        analyse(tg)
        print("\n" + "=" * 100 + "\n")