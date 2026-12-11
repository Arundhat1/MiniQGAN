"""Training-free analyses of the four entanglement topologies (all exact statevector simulation).

    python experiments/01_entanglement_ablation/static_analysis.py --part structure
    python experiments/01_entanglement_ablation/static_analysis.py --part expressibility
    python experiments/01_entanglement_ablation/static_analysis.py --part fit --target bimodal
    python experiments/01_entanglement_ablation/static_analysis.py --part bp_n
    python experiments/01_entanglement_ablation/static_analysis.py --part bp_depth

structure        total correlation of the targets under the binary encoding; best product-state fit.
expressibility   Meyer-Wallach entanglement, Sim et al. expressibility (KL to Haar), Jacobian rank.
fit              best total-variation distance reachable by direct maximum-likelihood fitting
                 (no discriminator): separates circuit CAPACITY from GAN training dynamics.
bp_n / bp_depth  variance of cost gradients at random initialisation vs. qubit number / depth.

All random numbers are seeded; outputs go to results/static_<part>[_<target>].json and figures/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.data import TARGETS  # noqa: E402
from src.quantum_generator import TOPOLOGIES, QuantumGenerator  # noqa: E402

RES, FIG = HERE / "results", HERE / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
COLORS = {"none": "#E69F00", "linear": "#56B4E9", "circular": "#0072B2", "full": "#D55E00"}
N, L = 4, 3  # baseline circuit: 4 qubits, 3 entangling blocks


def dump(name: str, obj) -> None:
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))


def make_gen(topology: str, n: int = N, layers: int = L, seed: int = 0) -> QuantumGenerator:
    torch.manual_seed(seed)
    return QuantumGenerator(n_qubits=n, n_layers=layers, seed=seed, topology=topology)


# =============================================================================
# structure of the targets
# =============================================================================
def bit_marginals(t: np.ndarray, n: int = N) -> np.ndarray:
    k = np.arange(2 ** n)
    return np.array([t[((k >> (n - 1 - i)) & 1) == 1].sum() for i in range(n)])


def product_dist(m: np.ndarray, n: int = N) -> np.ndarray:
    k = np.arange(2 ** n); p = np.ones(2 ** n)
    for i in range(n):
        p *= np.where(((k >> (n - 1 - i)) & 1) == 1, m[i], 1 - m[i])
    return p


def part_structure() -> None:
    from scipy.optimize import minimize
    ent = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    out = {}
    for name, tgt in TARGETS.items():
        t = tgt.bin_probs(2 ** N); m = bit_marginals(t)
        tv = lambda x: 0.5 * np.abs(t - product_dist(np.clip(x, 0, 1))).sum()
        rng = np.random.default_rng(0)
        best = min((minimize(tv, x0, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
                    for x0 in [m] + [rng.random(N) for _ in range(30)]), key=lambda r: r.fun)
        msb = t.reshape(2, -1).sum(1)
        out[name] = dict(
            bit_marginals_P1=m.tolist(),
            total_correlation_nats=float(sum(ent(np.array([1 - x, x])) for x in m) - ent(t)),
            tv_to_product_of_marginals=float(0.5 * np.abs(t - product_dist(m)).sum()),
            min_tv_over_all_product_distributions=float(best.fun),
            msb_conditional_pmf_max_diff=float(np.abs(t[:8] / msb[0] - t[8:] / msb[1]).max()),
        )
        print(name, json.dumps(out[name], indent=1))
    dump("static_structure", out)


# =============================================================================
# expressibility / entanglement / Jacobian rank
# =============================================================================
def state_qnode(gen: QuantumGenerator):
    return qml.QNode(lambda th: (gen._ansatz(th), qml.state())[1], gen.dev, diff_method=None)


def meyer_wallach(psi: np.ndarray, n: int) -> float:
    """Q = 2 (1 - mean_i Tr rho_i^2): 0 for product states, up to ~1 for highly entangled states."""
    t = psi.reshape((2,) * n); pur = []
    for i in range(n):
        m = np.moveaxis(t, i, 0).reshape(2, -1)
        rho = m @ m.conj().T
        pur.append(float(np.real(np.trace(rho @ rho))))
    return 2.0 * (1.0 - np.mean(pur))


def haar_bin_probs(dim: int, n_bins: int) -> np.ndarray:
    edges = np.linspace(0, 1, n_bins + 1)
    return np.diff(1 - (1 - edges) ** (dim - 1))     # CDF of P(F) = (d-1)(1-F)^(d-2)


def kl(p: np.ndarray, q: np.ndarray) -> float:
    m = p > 0
    return float((p[m] * np.log(p[m] / q[m])).sum())


def part_expressibility(n_mw: int = 400, n_pairs: int = 3000, n_bins: int = 75, n_jac: int = 100) -> None:
    dim = 2 ** N; rng = np.random.default_rng(0); out = {}
    qh = haar_bin_probs(dim, n_bins)
    # Haar floor: KL between a finite Haar-sampled fidelity histogram and the exact Haar law
    def haar_state():
        z = rng.normal(size=dim) + 1j * rng.normal(size=dim); return z / np.linalg.norm(z)
    f_haar = np.array([abs(np.vdot(haar_state(), haar_state())) ** 2 for _ in range(n_pairs)])
    floor = kl(np.histogram(f_haar, bins=np.linspace(0, 1, n_bins + 1))[0] / n_pairs, qh)
    for topo in TOPOLOGIES:
        gen = make_gen(topo); sq = state_qnode(gen); shape = (L + 1, N, 2)
        draw = lambda: rng.uniform(-math.pi, math.pi, shape)         # same law as the training init
        q = [meyer_wallach(np.asarray(sq(draw())), N) for _ in range(n_mw)]
        f = np.array([abs(np.vdot(np.asarray(sq(draw())), np.asarray(sq(draw())))) ** 2 for _ in range(n_pairs)])
        expr = kl(np.histogram(f, bins=np.linspace(0, 1, n_bins + 1))[0] / n_pairs, qh)
        ranks, sv_last = [], []
        for _ in range(n_jac):
            th = torch.tensor(draw(), dtype=torch.float64)
            J = torch.autograd.functional.jacobian(lambda x: gen.probabilities(x), th).reshape(dim, -1).numpy()
            s = np.linalg.svd(J, compute_uv=False)
            ranks.append(int((s > 1e-8 * s[0]).sum()))
            sv_last.append(float(s[min(len(s), dim) - 2] / s[0]))   # 15th singular value (rel.), the last non-trivial one
        out[topo] = dict(meyer_wallach_mean=float(np.mean(q)), meyer_wallach_std=float(np.std(q, ddof=1)),
                         expressibility_kl_to_haar=expr, jacobian_rank_mean=float(np.mean(ranks)),
                         jacobian_rank_min=int(min(ranks)), jacobian_rank_max=int(max(ranks)),
                         sv15_over_sv1_median=float(np.median(sv_last)))
        print(topo, json.dumps(out[topo]), flush=True)
    out["_meta"] = dict(haar_sampling_floor_kl=floor, n_mw=n_mw, n_pairs=n_pairs, n_bins=n_bins, n_jac=n_jac,
                        max_possible_jacobian_rank=dim - 1, init="U[-pi,pi]", n_qubits=N, n_blocks=L)
    print("Haar sampling floor KL:", floor)
    dump("static_expressibility", out)


# =============================================================================
# direct maximum-likelihood fit (capacity, no GAN)
# =============================================================================
def part_fit(target: str, restarts: int = 5, steps: int = 1200, lr: float = 0.05) -> None:
    t = torch.tensor(TARGETS[target].bin_probs(2 ** N), dtype=torch.float64); out = {}
    for topo in TOPOLOGIES:
        tvs = []
        for r in range(restarts):
            gen = make_gen(topo, seed=1000 + r)
            opt = torch.optim.Adam(gen.parameters(), lr=lr)
            for _ in range(steps):
                loss = -(t * torch.log(gen.probabilities() + 1e-12)).sum()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                tvs.append(float(0.5 * (gen.probabilities() - t).abs().sum()))
        out[topo] = dict(best_tv=min(tvs), median_tv=float(np.median(tvs)), all_tv=tvs)
        print(target, topo, json.dumps({k: v for k, v in out[topo].items() if k != 'all_tv'}), flush=True)
    out["_meta"] = dict(restarts=restarts, steps=steps, lr=lr, loss="cross-entropy -sum t log p",
                        init="U[-pi,pi], seeds 1000..")
    dump(f"static_fit_{target}", out)


# =============================================================================
# barren-plateau diagnostics: gradient variance at random initialisation
# =============================================================================
def grad_stats(topo: str, n: int, layers: int, n_init: int, rng: np.random.Generator) -> dict:
    """Variance over random inits of dC/dtheta_(0,0,0), and mean squared gradient per parameter.

    local  cost: C = <Z_0> = sum_k s_k p_k  (s_k = +1 if wire-0 bit is 0, else -1)
    global cost: C = Hellinger^2(p_theta, target) = 1 - sum_k sqrt(t_k p_k)   (bounded, smooth in amplitudes)
    """
    gen = make_gen(topo, n=n, layers=layers)
    t = torch.tensor(TARGETS["bimodal"].bin_probs(2 ** n), dtype=torch.float64)
    s = torch.where((torch.arange(2 ** n) >> (n - 1)) & 1 == 0, 1.0, -1.0).double()
    g_probe = {"local": [], "global": []}; g_sq = {"local": [], "global": []}
    for _ in range(n_init):
        th = torch.tensor(rng.uniform(-math.pi, math.pi, (layers + 1, n, 2)), dtype=torch.float64, requires_grad=True)
        p = gen.probabilities(th)
        costs = {"local": (s * p).sum(), "global": 1.0 - torch.sqrt(t * p.clamp_min(1e-300)).sum()}
        for name, c in costs.items():
            (g,) = torch.autograd.grad(c, th, retain_graph=True)
            g_probe[name].append(float(g[0, 0, 0])); g_sq[name].append(float((g ** 2).mean()))
    return {name: dict(var_probe=float(np.var(g_probe[name], ddof=1)), mean_sq_grad=float(np.mean(g_sq[name])),
                       probe_samples=g_probe[name]) for name in g_probe}


def part_bp(kind: str, n_init: int) -> None:
    import time
    rng = np.random.default_rng(123); out = {}; t0 = time.time()
    topos = list(TOPOLOGIES)
    if kind == "n":
        grid = [(n, 3) for n in (2, 3, 4, 5, 6, 7, 8)]
    elif kind == "n_ext":                      # larger n, entangling topologies that did not saturate by n=8
        grid = [(n, 3) for n in (9, 10)]; topos = ["circular", "full"]
    else:
        grid = [(6, d) for d in (1, 2, 3, 5, 8, 12)]
    for topo in topos:
        out[topo] = {}
        for n, d in grid:
            out[topo][f"{n}_{d}"] = grad_stats(topo, n, d, n_init, rng)
            r = out[topo][f"{n}_{d}"]
            print(f"{topo:8s} n={n} L={d}  var(local)={r['local']['var_probe']:.3e}  var(global)={r['global']['var_probe']:.3e}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
    out["_meta"] = dict(n_init=n_init, init="U[-pi,pi]", probe_parameter="theta[0,0,0] (first RY on wire 0)", grid=grid, rng_seed=123)
    dump(f"static_bp_{kind}", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["structure", "expressibility", "fit", "bp_n", "bp_n_ext", "bp_depth"])
    ap.add_argument("--target", default="bimodal", choices=sorted(TARGETS))
    ap.add_argument("--n-init", type=int, default=200)
    ap.add_argument("--restarts", type=int, default=5)
    a = ap.parse_args()
    {"structure": part_structure, "expressibility": part_expressibility,
     "fit": lambda: part_fit(a.target, restarts=a.restarts), "bp_n": lambda: part_bp("n", a.n_init), "bp_n_ext": lambda: part_bp("n_ext", a.n_init),
     "bp_depth": lambda: part_bp("depth", a.n_init)}[a.part]()