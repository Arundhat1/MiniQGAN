import numpy as np
import pytest

from src.data import TARGETS, BimodalGaussian, LocalizationRSS
from src.evaluate import compute_metrics, reference_floors, total_variation, wasserstein1


def test_bin_probs_sum_to_one_and_are_bimodal():
    p = BimodalGaussian().bin_probs(16)
    assert p.sum() == pytest.approx(1.0) and np.all(p >= 0)
    assert p[8] < 1e-3 < p[3]


def test_sample_statistics():
    x = BimodalGaussian().sample(50000, np.random.default_rng(0))
    assert abs(x.mean()) < 0.05 and abs((x < 0).mean() - 0.5) < 0.01


def test_metric_identities():
    a = np.random.default_rng(0).normal(size=1000)
    assert wasserstein1(a, a) == 0 and total_variation([.5, .5], [.5, .5]) == 0
    assert wasserstein1(a, a + 1.0) == pytest.approx(1.0)


def test_mode_collapse_is_detected():
    t = BimodalGaussian()
    real = t.sample(5000, np.random.default_rng(1))
    good = compute_metrics(t.sample(5000, np.random.default_rng(2)), real, t)
    collapsed = compute_metrics(np.random.default_rng(3).normal(-2, 0.5, 5000), real, t)
    assert good["modes_covered"] == 2 and collapsed["modes_covered"] == 1
    assert collapsed["w1"] > 10 * good["w1"] and collapsed["mode_weights"][0] > 0.99


def test_localization_rss_target_properties_and_consistency():
    tgt = TARGETS["rss_localization"]
    assert isinstance(tgt, LocalizationRSS)
    assert tgt.x_min == -90.0 and tgt.x_max == -30.0
    assert len(tgt.means) == len(tgt.stds) == len(tgt.weights) == 2
    assert tgt.cdf(-90.0) == pytest.approx(0.0, abs=1e-12)
    assert tgt.cdf(-30.0) == pytest.approx(1.0, abs=1e-12)

    p = tgt.bin_probs(16)
    assert p.shape == (16,) and p.sum() == pytest.approx(1.0) and np.all(p >= 0)
    assert p[7] < 1e-2 < p[3] and p[8] < 1e-2 < p[12]

    samples = tgt.sample(50000, np.random.default_rng(0))
    assert np.all((samples >= -90.0) & (samples <= -30.0))
    emp = np.histogram(samples, bins=np.linspace(-90.0, -30.0, 17))[0] / len(samples)
    assert total_variation(emp, p) < 0.01

    floors = reference_floors(tgt, n=4000)
    assert floors["sampling_floor"]["tv"] < 0.05 and floors["grid_floor"]["tv"] < 0.05
