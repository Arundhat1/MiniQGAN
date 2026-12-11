import numpy as np
import torch
import torch.nn.functional as F

from src.discriminator import Discriminator
from src.quantum_generator import QuantumGenerator
from src.train import TrainConfig, discriminator_loss, set_seed, train


def test_discriminator_loss_matches_bce_with_logits():
    dr, df = torch.randn(32), torch.randn(32)
    ref = 0.5 * (F.binary_cross_entropy_with_logits(dr, torch.ones(32))
                 + F.binary_cross_entropy_with_logits(df, torch.zeros(32)))
    assert torch.allclose(discriminator_loss(dr, df), ref, atol=1e-6)


def _tiny(model, **kw):
    return TrainConfig(model=model, seed=0, steps=20, eval_every=10, batch_size=64,
                       n_eval=500, n_final=500, **kw)


def test_quantum_training_loop_runs_and_updates_both_networks():
    cfg = _tiny("quantum")
    res = train(cfg, verbose=False)
    assert len(res["g_loss"]) == len(res["d_loss"]) == 20
    assert np.isfinite(res["g_loss"]).all() and np.isfinite(res["d_loss"]).all()
    assert len(res["eval_step"]) == 3 and res["final_samples"].shape == (500,)
    # rebuild the initial generator with the identical RNG order used in train()
    set_seed(0); Discriminator(cfg.d_hidden); init = QuantumGenerator(4, 3, seed=0).theta.detach().numpy()
    assert np.abs(res["theta"] - init).max() > 1e-4          # generator parameters moved
    assert res["n_gen_params"] == 32


def test_classical_training_loop_runs():
    res = train(_tiny("classical"), verbose=False)
    assert np.isfinite(res["g_loss"]).all() and res["final_samples"].shape == (500,)


def test_training_is_reproducible():
    a = train(_tiny("quantum"), verbose=False)
    b = train(_tiny("quantum"), verbose=False)
    assert np.allclose(a["g_loss"], b["g_loss"]) and np.allclose(a["d_loss"], b["d_loss"])


def test_quantum_training_reduces_wasserstein_distance():
    cfg = TrainConfig(model="quantum", seed=0, steps=400, eval_every=100, n_eval=3000, n_final=1000)
    res = train(cfg, verbose=False)
    assert res["w1"][-1] < 0.5 * res["w1"][0]


def test_categorical_control_trains_and_samples_are_valid():
    res = train(_tiny("categorical"), verbose=False)
    assert np.isfinite(res["g_loss"]).all() and res["n_gen_params"] == 16
    assert res["final_samples"].min() >= -4.0 and res["final_samples"].max() < 4.0