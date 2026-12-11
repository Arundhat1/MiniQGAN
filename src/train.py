"""Adversarial training of the quantum GAN and the classical baseline.

Losses (D = sigmoid(logit) = probability the input is real)
-----------------------------------------------------------
Discriminator (both models):
    L_D = 1/2 * ( E_real[-log D(x)] + E_fake[-log(1 - D(x))] )        (equilibrium: ln 2)

Classical generator (non-saturating GAN loss, Monte-Carlo over latent noise):
    L_G = E_z[ -log D(G(z)) ]

Quantum generator.  The generator distribution is discrete, q_theta(x) = p_theta(k)/dx on
bin k, so the expectation over generated samples is an *exact finite sum*:
    L_G(theta) = E_{k~p_theta} E_{u~U(0,1)} [ -log D(x_k(u)) ]
               = sum_k p_theta(k) * E_u[ -log D(x_k(u)) ]
The sum is differentiable in theta through p_theta(k) only (D and x_k(u) do not depend on
theta), so   dL_G/dtheta_j = sum_k  d p_theta(k)/dtheta_j * E_u[-log D(x_k(u))].
No gradient is taken through a random measurement outcome.  The inner E_u is estimated with
`n_dequant` fresh uniform draws per bin (unbiased).  This is the loss of Zoufal et al. (2019).

For the *discriminator* update the quantum generator supplies genuine finite-shot measurement
samples (`batch_size` shots per iteration); this step needs no generator gradient.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .classical_generator import CategoricalGenerator, ClassicalGenerator
from .data import TARGETS, X_MAX, X_MIN, BimodalGaussian
from .discriminator import Discriminator, n_params
from .evaluate import compute_metrics
from .quantum_generator import QuantumGenerator


@dataclass
class TrainConfig:
    model: str = "quantum"          # "quantum" | "classical" | "categorical" (control)
    tag: str = ""                   # result-file prefix (defaults to model)
    seed: int = 0
    steps: int = 2000
    batch_size: int = 256           # real batch size == fake batch size == shots per D step
    lr_d: float = 1e-2
    lr_g: float = 0.002
    d_hidden: int = 16
    n_qubits: int = 4
    n_layers: int = 3
    entanglement: str = "circular"   # quantum only: none | linear | circular | full
    target: str = "bimodal"         # key of data.TARGETS
    g_hidden: int = 4
    latent_dim: int = 1
    n_dequant: int = 4              # dequantisation draws per bin in the exact quantum G loss
    eval_every: int = 50
    n_eval: int = 5000
    n_final: int = 10000


# --------------------------------------------------------------------------- losses
def discriminator_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    """Logits in.  -log sigmoid(l) = softplus(-l);  -log(1 - sigmoid(l)) = softplus(l)."""
    return 0.5 * (F.softplus(-d_real).mean() + F.softplus(d_fake).mean())


def generator_loss_sampled(d_fake: torch.Tensor) -> torch.Tensor:
    """Non-saturating loss E[-log D(G(z))] (classical generator)."""
    return F.softplus(-d_fake).mean()


def _scale_for_disc(x: torch.Tensor, x_min: float, x_max: float) -> torch.Tensor:
    """Affinely map [x_min, x_max] to [-4, 4] for discriminator conditioning; identity on [-4, 4]."""
    if x_min == X_MIN and x_max == X_MAX:
        return x
    return X_MIN + (x - x_min) * (X_MAX - X_MIN) / (x_max - x_min)


def generator_loss_exact(gen: QuantumGenerator, disc: Discriminator, n_dequant: int,
                         x_min: float = X_MIN, x_max: float = X_MAX) -> torch.Tensor:
    """sum_k p_theta(k) * E_u[-log D(x_k(u))]  -- differentiable w.r.t. gen.theta."""
    p = gen.probabilities().to(torch.float32)                     # (K,), carries the gradient
    k = torch.arange(gen.n_bins).unsqueeze(1).expand(-1, n_dequant)
    x = gen.dequantize(k)                                          # (K, m), no theta dependence
    x_disc = _scale_for_disc(x.reshape(-1), x_min, x_max)
    per_bin = F.softplus(-disc(x_disc)).reshape(gen.n_bins, n_dequant).mean(dim=1)
    return (p * per_bin).sum()


# --------------------------------------------------------------------------- training
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(cfg: TrainConfig, verbose: bool = True) -> dict:
    set_seed(cfg.seed)
    target = TARGETS[cfg.target]
    x_min = float(getattr(target, "x_min", X_MIN))
    x_max = float(getattr(target, "x_max", X_MAX))
    data_rng = np.random.default_rng(cfg.seed + 10_000)
    real_eval = target.sample(cfg.n_eval, np.random.default_rng(12345))  # fixed

    disc = Discriminator(cfg.d_hidden)
    if cfg.model == "quantum":
        gen = QuantumGenerator(cfg.n_qubits, cfg.n_layers, x_min=x_min, x_max=x_max,
                               seed=cfg.seed, topology=cfg.entanglement)
    elif cfg.model == "classical":
        gen = ClassicalGenerator(cfg.latent_dim, cfg.g_hidden)
    elif cfg.model == "categorical":     # control: same grid + exact loss, no circuit
        gen = CategoricalGenerator(cfg.n_qubits, x_min=x_min, x_max=x_max)
    else:
        raise ValueError(cfg.model)
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg.lr_d, betas=(0.5, 0.999))
    opt_g = torch.optim.Adam(gen.parameters(), lr=cfg.lr_g, betas=(0.5, 0.999))

    hist = dict(g_loss=[], d_loss=[], g_grad_norm=[], eval_step=[], w1=[], tv=[], mode_weights=[],
                modes_covered=[], hq_fraction=[])
    t0 = time.time()
    for step in range(cfg.steps + 1):
        if step % cfg.eval_every == 0:                                   # ---- logging
            m = compute_metrics(gen.sample(cfg.n_eval).numpy(), real_eval, target)
            hist["eval_step"].append(step)
            for key in ("w1", "tv", "mode_weights", "modes_covered", "hq_fraction"):
                hist[key].append(m[key])
            if verbose and step % (cfg.eval_every * 8) == 0:
                print(f"[{cfg.tag or cfg.model} s{cfg.seed}] step {step:5d}  W1={m['w1']:.3f}  "
                      f"TV={m['tv']:.3f}  modes={m['mode_weights'].round(2)}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
        if step == cfg.steps:
            break

        # ---- (1) discriminator step: real data vs *measured* / sampled fake data
        real = torch.from_numpy(target.sample(cfg.batch_size, data_rng)).float()
        fake = gen.sample(cfg.batch_size)                                # no gradient
        d_loss = discriminator_loss(
            disc(_scale_for_disc(real, x_min, x_max)),
            disc(_scale_for_disc(fake, x_min, x_max)),
        )
        opt_d.zero_grad(); d_loss.backward(); opt_d.step()

        # ---- (2) generator step
        if cfg.model in ("quantum", "categorical"):
            g_loss = generator_loss_exact(gen, disc, cfg.n_dequant, x_min=x_min, x_max=x_max)
        else:
            z = torch.randn(cfg.batch_size, cfg.latent_dim)
            g_loss = generator_loss_sampled(disc(_scale_for_disc(gen(z), x_min, x_max)))
        opt_g.zero_grad(); g_loss.backward()
        hist["g_grad_norm"].append(float(torch.sqrt(sum((p.grad ** 2).sum() for p in gen.parameters()))))
        opt_g.step()

        hist["g_loss"].append(float(g_loss)); hist["d_loss"].append(float(d_loss))

    final = gen.sample(cfg.n_final).numpy()
    out = dict(
        config=asdict(cfg), final_samples=final,
        g_loss=np.array(hist["g_loss"]), d_loss=np.array(hist["d_loss"]),
        g_grad_norm=np.array(hist["g_grad_norm"]),
        eval_step=np.array(hist["eval_step"]), w1=np.array(hist["w1"]), tv=np.array(hist["tv"]),
        mode_weights=np.array(hist["mode_weights"]), modes_covered=np.array(hist["modes_covered"]),
        hq_fraction=np.array(hist["hq_fraction"]),
        n_gen_params=n_params(gen), n_disc_params=n_params(disc), seconds=time.time() - t0,
    )
    if cfg.model == "quantum":
        out["theta"] = gen.theta.detach().numpy()
    return out


def save_run(res: dict, out_dir: Path) -> Path:
    cfg = res["config"]
    path = Path(out_dir) / f"{cfg['tag'] or cfg['model']}_seed{cfg['seed']}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in res.items() if k != "config"}
    np.savez(path, config_json=json.dumps(cfg), **arrays)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Train MiniQGAN / classical baseline")
    ap.add_argument("--model", nargs="+", default=["quantum", "classical"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="", help="result prefix (only with a single --model)")
    defaults = TrainConfig()
    for name in ("steps", "batch_size", "d_hidden", "n_qubits", "n_layers", "g_hidden",
                 "latent_dim", "n_dequant", "eval_every"):
        ap.add_argument(f"--{name.replace('_', '-')}", type=int, default=getattr(defaults, name))
    ap.add_argument("--entanglement", default="circular", choices=("none", "linear", "circular", "full"))
    ap.add_argument("--target", default="bimodal", choices=sorted(TARGETS))
    ap.add_argument("--lr-d", type=float, default=None)
    ap.add_argument("--lr-g", type=float, default=None)
    args = ap.parse_args()

    # per-model default generator learning rates (chosen on a held-out dev seed, see README)
    lr_g_default = {"quantum": 0.002, "classical": 1e-3, "categorical": 0.005}
    lr_d_default = {"quantum": 1e-2, "classical": 1e-3, "categorical": 1e-2}
    for model in args.model:
        for seed in args.seeds:
            cfg = TrainConfig(
                model=model, tag=args.tag if len(args.model) == 1 else "", seed=seed,
                steps=args.steps, batch_size=args.batch_size,
                lr_d=args.lr_d if args.lr_d is not None else lr_d_default[model],
                lr_g=args.lr_g if args.lr_g is not None else lr_g_default[model],
                d_hidden=args.d_hidden, n_qubits=args.n_qubits, n_layers=args.n_layers,
                g_hidden=args.g_hidden, latent_dim=args.latent_dim, n_dequant=args.n_dequant,
                eval_every=args.eval_every, entanglement=args.entanglement, target=args.target,
            )
            res = train(cfg)
            print("saved", save_run(res, Path(args.out)))


if __name__ == "__main__":
    main()