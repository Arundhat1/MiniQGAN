"""Evaluation: metrics, expressivity check, plots and summary tables.

Metrics (all computed from *samples*, identically for every generator):
  * w1            1-D Wasserstein-1 distance to a fixed real evaluation set
                  (resolution-free; uses sorted samples, equal sample sizes).
  * tv            total-variation distance between the 16-bin histograms
                  (plus 2 tail bins) of generated samples and the exact target mass.
  * mode_weights  fraction of generated samples nearest to each target mode.
  * modes_covered number of modes whose weight is >= half its target weight.
                  < n_modes  <=>  (partial) mode collapse.
  * hq_fraction   fraction of samples within 3 sigma of some mode ("high quality").
"""
from __future__ import annotations

import numpy as np

from .data import X_MAX, X_MIN, BimodalGaussian

N_TV_BINS = 16


def wasserstein1(x: np.ndarray, y: np.ndarray) -> float:
    """W1 between two empirical distributions with the same number of points."""
    x, y = np.sort(np.asarray(x, float)), np.sort(np.asarray(y, float))
    assert x.shape == y.shape
    return float(np.mean(np.abs(x - y)))


def _target_bounds(target) -> tuple[float, float]:
    return float(getattr(target, "x_min", X_MIN)), float(getattr(target, "x_max", X_MAX))


def histogram_pmf(x: np.ndarray, n_bins: int = N_TV_BINS,
                  x_min: float = X_MIN, x_max: float = X_MAX) -> np.ndarray:
    """Empirical mass in n_bins equal bins of [x_min, x_max] plus two tail bins."""
    x = np.asarray(x, float)
    edges = np.concatenate([[-np.inf], np.linspace(x_min, x_max, n_bins + 1), [np.inf]])
    counts, _ = np.histogram(x, bins=edges)
    return counts / len(x)


def target_pmf(target: BimodalGaussian, n_bins: int = N_TV_BINS) -> np.ndarray:
    x_min, x_max = _target_bounds(target)
    edges = np.linspace(x_min, x_max, n_bins + 1)
    c = target.cdf(edges)
    return np.concatenate([[c[0]], np.diff(c), [1.0 - c[-1]]])


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def compute_metrics(samples: np.ndarray, real_eval: np.ndarray, target: BimodalGaussian) -> dict:
    samples = np.asarray(samples, float)
    x_min, x_max = _target_bounds(target)
    n_modes = len(target.means)
    assign = target.mode_assignment(samples)
    weights = np.array([(assign == m).mean() for m in range(n_modes)])
    covered = int(np.sum(weights >= 0.5 * np.asarray(target.weights)))
    dist = np.abs(samples[:, None] - np.asarray(target.means)[None, :])
    hq = float(np.mean(np.any(dist < 3 * np.asarray(target.stds)[None, :], axis=1)))
    return dict(
        w1=wasserstein1(samples, real_eval),
        tv=total_variation(histogram_pmf(samples, x_min=x_min, x_max=x_max), target_pmf(target)),
        mode_weights=weights,
        modes_covered=covered,
        hq_fraction=hq,
    )


# =============================================================================
# Reference floors and expressivity check
# =============================================================================
def reference_floors(target: BimodalGaussian, n: int = 10000, n_bins: int = N_TV_BINS) -> dict:
    """Metric values that *cannot* be beaten by a finite-sample / finite-resolution generator.

    * sampling_floor : real vs. an independent real sample of the same size (pure sampling noise)
    * grid_floor     : an *ideal* 16-bin piecewise-constant generator (exact bin masses +
                       uniform dequantisation) vs. a real sample - the best any generator with
                       this output grid can do, whatever its circuit.
    """
    x_min, x_max = _target_bounds(target)
    real = target.sample(n, np.random.default_rng(54321))
    real2 = target.sample(n, np.random.default_rng(999))
    pmf = target.bin_probs(n_bins)
    rng = np.random.default_rng(7)
    k = rng.choice(n_bins, size=n, p=pmf)
    ideal = x_min + (k + rng.random(n)) * (x_max - x_min) / n_bins
    tpmf = target_pmf(target, n_bins)
    return dict(
        sampling_floor=dict(w1=wasserstein1(real, real2),
                            tv=total_variation(histogram_pmf(real2, x_min=x_min, x_max=x_max), tpmf)),
        grid_floor=dict(w1=wasserstein1(real, ideal),
                        tv=total_variation(histogram_pmf(ideal, x_min=x_min, x_max=x_max), tpmf)),
    )


def circuit_expressivity(target: BimodalGaussian, n_qubits: int = 4, n_layers: int = 3,
                         restarts: int = 4, steps: int = 1500, lr: float = 0.05) -> dict:
    """Can the ansatz represent the target at all?  Fit p_theta directly to the exact target bin
    masses by minimising the cross-entropy -sum_k t_k log p_theta(k) (no discriminator, no
    adversarial dynamics).  Returns the best total-variation distance between p_theta and t over
    random restarts.  Separates *ansatz capacity* from *GAN training dynamics*.
    """
    import torch

    from .quantum_generator import QuantumGenerator

    t = torch.tensor(target.bin_probs(2 ** n_qubits), dtype=torch.float64)
    best = 1.0
    for r in range(restarts):
        torch.manual_seed(1000 + r)
        gen = QuantumGenerator(n_qubits, n_layers, seed=r)
        opt = torch.optim.Adam(gen.parameters(), lr=lr)
        for _ in range(steps):
            loss = -(t * torch.log(gen.probabilities() + 1e-12)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            best = min(best, float(0.5 * (gen.probabilities() - t).abs().sum()))
    return dict(best_tv_bin_probs=best, restarts=restarts, steps=steps,
                n_parameters=int((n_layers + 1) * n_qubits * 2))


# =============================================================================
# Loading, summary, plots
# =============================================================================
LABELS = {"quantum": "Quantum G", "classical": "Classical G (small)",
          "classical_large": "Classical G (large)",
          "categorical": "Categorical control (no circuit)"}
COLORS = {"quantum": "#0072B2", "classical": "#D55E00", "classical_large": "#009E73",
          "categorical": "#CC79A7"}


def load_runs(results_dir) -> dict[str, list[dict]]:
    import json
    from pathlib import Path

    runs: dict[str, list[dict]] = {}
    for p in sorted(Path(results_dir).glob("*_seed*.npz")):
        z = np.load(p, allow_pickle=False)
        d = {k: z[k] for k in z.files if k != "config_json"}
        d["config"] = json.loads(str(z["config_json"]))
        tag = d["config"]["tag"] or d["config"]["model"]
        runs.setdefault(tag, []).append(d)
    return {k: sorted(v, key=lambda r: r["config"]["seed"]) for k, v in runs.items()}


def _smooth(y: np.ndarray, w: int = 50) -> np.ndarray:
    k = np.ones(w) / w
    return np.convolve(np.pad(y, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def _label(tag: str, runs: dict) -> str:
    return f"{LABELS.get(tag, tag)} [{int(runs[tag][0]['n_gen_params'])} params]"


def summarise(runs: dict, target: BimodalGaussian) -> dict:
    real = target.sample(10000, np.random.default_rng(54321))
    summary: dict = {}
    for tag, rs in runs.items():
        rows = []
        for r in rs:
            m = compute_metrics(r["final_samples"], real, target)
            tail = max(1, len(r["w1"]) // 5)
            rows.append(dict(
                w1=m["w1"], tv=m["tv"], hq=m["hq_fraction"], covered=m["modes_covered"],
                w_mode0=float(m["mode_weights"][0]),
                w1_tail_std=float(np.std(r["w1"][-tail:])),
                w1_tail_mean=float(np.mean(r["w1"][-tail:])),
                d_loss_tail=float(np.mean(r["d_loss"][-200:])),
                g_loss_tail=float(np.mean(r["g_loss"][-200:])),
            ))
        agg = {k: (float(np.mean([x[k] for x in rows])), float(np.std([x[k] for x in rows])))
               for k in rows[0]}
        agg["min_modes_covered"] = int(min(x["covered"] for x in rows))
        agg["n_seeds"] = len(rows)
        agg["n_gen_params"] = int(rs[0]["n_gen_params"])
        agg["per_seed_w1"] = [x["w1"] for x in rows]
        summary[tag] = agg
    return summary


def write_summary(summary: dict, floors: dict, expr: dict | None, path) -> str:
    f = lambda t: f"{t[0]:.3f} ± {t[1]:.3f}"
    lines = ["| Generator | G params | final W1 ↓ | final TV ↓ | high-quality frac ↑ | "
             "mode-0 weight (target 0.50) | min modes covered (of 2) | W1 std over last 20% ↓ |",
             "|---|---|---|---|---|---|---|---|"]
    for tag, s in summary.items():
        lines.append(f"| {LABELS.get(tag, tag)} | {s['n_gen_params']} | {f(s['w1'])} | {f(s['tv'])} | "
                     f"{f(s['hq'])} | {f(s['w_mode0'])} | {s['min_modes_covered']} | "
                     f"{f(s['w1_tail_std'])} |")
    sf, gf = floors["sampling_floor"], floors["grid_floor"]
    lines += ["", f"Mean ± std over {next(iter(summary.values()))['n_seeds']} seeds (10 000 samples each).",
              f"Sampling-noise floor (real vs real): W1 = {sf['w1']:.3f}, TV = {sf['tv']:.3f}.",
              f"16-bin grid floor (ideal piecewise-constant generator): W1 = {gf['w1']:.3f}, "
              f"TV = {gf['tv']:.3f}."]
    if expr:
        lines.append(f"Ansatz expressivity (direct fit to the 16 target bin masses, best of "
                     f"{expr['restarts']} restarts, {expr['n_parameters']} params): "
                     f"TV(p_theta, target) = {expr['best_tv_bin_probs']:.4f}.")
    text = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return text


def make_plots(runs: dict, target: BimodalGaussian, out_dir, summary: dict, floors: dict) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    out = Path(out_dir)
    tags = list(runs)
    x_min, x_max = _target_bounds(target)
    xs = np.linspace(x_min, x_max, 600)
    pdf = np.gradient(target.cdf(xs), xs)
    bins = np.linspace(x_min, x_max, N_TV_BINS * 2 + 1)  # finer than the generator grid
    saved = []

    # ---- 1. real vs generated (seed 0)
    fig, axes = plt.subplots(1, len(tags), figsize=(5 * len(tags), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    real = target.sample(10000, np.random.default_rng(54321))
    for ax, tag in zip(axes, tags):
        r = runs[tag][0]
        ax.hist(real, bins=bins, density=True, color="0.8", label="real samples")
        ax.hist(r["final_samples"], bins=bins, density=True, histtype="step", lw=2,
                color=COLORS.get(tag), label="generated samples")
        ax.plot(xs, pdf, "k--", lw=1, label="true density")
        if "theta" in r:  # exact (infinite-shot) density of the trained circuit
            from .quantum_generator import QuantumGenerator
            g = QuantumGenerator(r["config"]["n_qubits"], r["config"]["n_layers"],
                                 x_min=x_min, x_max=x_max)
            import torch
            g.theta.data = torch.tensor(r["theta"])
            p = g.probabilities().detach().numpy()
            edges = np.linspace(x_min, x_max, g.n_bins + 1)
            ax.stairs(p / g.bin_width, edges, color="k", lw=1, alpha=0.6,
                      label=r"exact $p_\theta(k)/\Delta x$")
        ax.set_title(f"{_label(tag, runs)}\nseed 0, after {r['config']['steps']} steps", fontsize=10)
        ax.set_xlabel("x")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("density")
    fig.tight_layout(); fig.savefig(out / "distributions_seed0.png", dpi=150); plt.close(fig)
    saved.append("distributions_seed0.png")

    # ---- 2. all seeds overlaid
    fig, axes = plt.subplots(1, len(tags), figsize=(5 * len(tags), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, tag in zip(axes, tags):
        for r in runs[tag]:
            h, e = np.histogram(r["final_samples"], bins=bins, density=True)
            ax.stairs(h, e, color=COLORS.get(tag), alpha=0.6, lw=1.2)
        ax.plot(xs, pdf, "k--", lw=1.5, label="true density")
        ax.set_title(f"{_label(tag, runs)}\nall {len(runs[tag])} seeds", fontsize=10)
        ax.set_xlabel("x"); ax.legend(fontsize=8)
    axes[0].set_ylabel("density")
    fig.tight_layout(); fig.savefig(out / "distributions_all_seeds.png", dpi=150); plt.close(fig)
    saved.append("distributions_all_seeds.png")

    # ---- 3. loss curves (mean over seeds, min-max band; 50-step moving average)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, title in zip(axes, ("g_loss", "d_loss"), ("Generator loss", "Discriminator loss")):
        for tag in tags:
            arr = np.stack([_smooth(r[key]) for r in runs[tag]])
            x = np.arange(arr.shape[1])
            ax.plot(x, arr.mean(0), color=COLORS.get(tag), label=LABELS.get(tag, tag))
            ax.fill_between(x, arr.min(0), arr.max(0), color=COLORS.get(tag), alpha=0.15)
        ax.axhline(np.log(2), color="k", ls=":", lw=1, label="ln 2 (ideal D = 1/2)")
        ax.set_title(title + " (50-step moving avg)"); ax.set_xlabel("training step")
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "loss_curves.png", dpi=150); plt.close(fig)
    saved.append("loss_curves.png")

    # ---- 4. training dynamics: W1, TV, mode weight vs step, every seed
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for tag in tags:
        for i, r in enumerate(runs[tag]):
            kw = dict(color=COLORS.get(tag), alpha=0.55, lw=1,
                      label=LABELS.get(tag, tag) if i == 0 else None)
            axes[0].plot(r["eval_step"], r["w1"], **kw)
            axes[1].plot(r["eval_step"], r["tv"], **kw)
            axes[2].plot(r["eval_step"], r["mode_weights"][:, 0], **kw)
    axes[0].axhline(floors["sampling_floor"]["w1"], color="k", ls=":", lw=1)
    axes[0].axhline(floors["grid_floor"]["w1"], color="k", ls="--", lw=1)
    axes[1].axhline(floors["sampling_floor"]["tv"], color="k", ls=":", lw=1, label="sampling floor")
    axes[1].axhline(floors["grid_floor"]["tv"], color="k", ls="--", lw=1, label="16-bin grid floor")
    axes[2].axhline(0.5, color="k", ls=":", lw=1)
    for ax, t in zip(axes, ("Wasserstein-1 to real data", "Total variation (16 bins)",
                            "Weight on left mode (target 0.5)")):
        ax.set_title(t); ax.set_xlabel("training step"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "training_dynamics.png", dpi=150); plt.close(fig)
    saved.append("training_dynamics.png")

# ---- 5. final comparison (per-seed dots + mean)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, key, fl in zip(axes, ("w1", "tv"), ("w1", "tv")):
        for i, tag in enumerate(tags):
            vals = [compute_metrics(r["final_samples"],
                                    target.sample(10000, np.random.default_rng(54321)), target)[key]
                    for r in runs[tag]]
            ax.scatter(np.full(len(vals), i) + np.linspace(-.12, .12, len(vals)), vals,
                       color=COLORS.get(tag), s=25)
            ax.hlines(np.mean(vals), i - .25, i + .25, color=COLORS.get(tag), lw=2)
            ax.axhline(floors["sampling_floor"][fl], color="k", ls=":", lw=1, label="sampling floor")
            ax.axhline(floors["grid_floor"][fl], color="k", ls="--", lw=1, label="16-bin grid floor")
            ax.set_xticks(range(len(tags))); ax.set_xticklabels([LABELS.get(t, t) for t in tags],
                                                            fontsize=8, rotation=10)
        ax.set_title({"w1": "Final W1 (lower is better)", "tv": "Final TV (lower is better)"}[key])
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "final_comparison.png", dpi=150); plt.close(fig)
    saved.append("final_comparison.png")
    return saved

def main() -> None:
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Evaluate saved MiniQGAN runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--skip-expressivity", action="store_true")
    a = ap.parse_args()
    target = BimodalGaussian()
    runs = load_runs(a.results)
    if not runs:
        raise SystemExit(f"no runs found in {a.results}; run `python -m src.train` first")
    floors = reference_floors(target)
    expr = None if a.skip_expressivity else circuit_expressivity(target)
    summary = summarise(runs, target)
    text = write_summary(summary, floors, expr, Path(a.results) / "summary.md")
    with open(Path(a.results) / "summary.json", "w") as fh:
        json.dump(dict(summary=summary, floors=floors, expressivity=expr), fh, indent=2)
    print(text)
    print("plots:", make_plots(runs, target, a.results, summary, floors))

if __name__ == "__main__":
    main()
