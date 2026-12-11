"""Target 1-D distributions for MiniQGAN.

Includes:
  * BimodalGaussian : synthetic 1-D bimodal Gaussian mixture on [-4, 4].
  * LocalizationRSS : analytical RSS distribution in [-90, -30] dBm under
    the indoor log-normal path-loss model and a bimodal 2-D room position prior.

Besides sampling, each target provides the *exact* probability mass it assigns
to each bin of the generator's grid (`bin_probs`) and its exact CDF (`cdf`),
used for evaluation (total-variation distance) and ansatz expressivity checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm, rice

X_MIN, X_MAX = -4.0, 4.0  # default support of the generator's output grid


@dataclass(frozen=True)
class BimodalGaussian:
    means: tuple[float, float] = (-2.0, 2.0)
    stds: tuple[float, float] = (0.5, 0.5)
    weights: tuple[float, float] = (0.5, 0.5)

    @property
    def x_min(self) -> float:
        return X_MIN

    @property
    def x_max(self) -> float:
        return X_MAX

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        comp = rng.choice(len(self.weights), size=n, p=np.asarray(self.weights))
        mu = np.asarray(self.means)[comp]
        sd = np.asarray(self.stds)[comp]
        return rng.normal(mu, sd)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        for w, m, s in zip(self.weights, self.means, self.stds):
            z = (x - m) / (s * math.sqrt(2.0))
            out += w * 0.5 * (1.0 + np.vectorize(math.erf)(z))
        return out

    def bin_probs(self, n_bins: int, x_min: float = X_MIN, x_max: float = X_MAX) -> np.ndarray:
        """Exact mass in each of `n_bins` equal bins of [x_min, x_max].

        The (tiny) mass outside the range is folded into the outermost bins so
        that the vector sums to 1.
        """
        edges = np.linspace(x_min, x_max, n_bins + 1)
        c = self.cdf(edges)
        c[0], c[-1] = 0.0, 1.0
        return np.diff(c)

    def mode_assignment(self, x: np.ndarray) -> np.ndarray:
        """Index of the nearest mode centre for every sample."""
        d = np.abs(np.asarray(x)[:, None] - np.asarray(self.means)[None, :])
        return d.argmin(axis=1)


@dataclass(frozen=True)
class LocalizationRSS:
    """Analytical indoor RSS distribution for cooperative localization under a
    bimodal 2-D target-position prior and the log-normal path-loss model:

        P_ij = P_0 - 10 * n * log10(d_ij / d_0) + X_sigma,   X_sigma ~ N(0, sigma^2)

    Physical parameters (indoor standard values):
      * p0           : -30.0 dBm reference received power at d0 = 1 m
      * path_loss_exp: 3.0 indoor path-loss exponent (n)
      * sigma        : 4.0 dB log-normal shadowing standard deviation
      * d0           : 1.0 m reference distance
      * anchor       : (0.0, 0.0) m fixed anchor position
      * room_means   : ((30.0, 10.0), (3.0, 1.0)) m — centers of two rooms
                       separated by a wall (distances R_0 = sqrt(1000) ~ 31.62 m
                       and R_1 = sqrt(10) ~ 3.16 m, giving mean path-loss RSS
                       of -75 dBm and -45 dBm respectively)
      * room_taus    : (3.0, 0.5) m — isotropic 2-D Gaussian position std in
                       each room; Euclidean distance d = ||p - anchor|| follows
                       a Rice(R_m, tau_m) distribution
      * room_weights : (0.5, 0.5) prior probability of each room
      * x_min, x_max : [-90.0, -30.0] dBm indoor RSS range (truncated)

    The CDF and bin probabilities are computed by exact 1-D Gauss-Legendre
    quadrature integrating the conditional Gaussian shadowing CDF/PDF against
    the analytical Rice distance PDF (no Monte Carlo).
    """

    p0: float = -30.0
    path_loss_exp: float = 3.0
    sigma: float = 4.0
    d0: float = 1.0
    anchor: tuple[float, float] = (0.0, 0.0)
    room_means: tuple[tuple[float, float], tuple[float, float]] = ((30.0, 10.0), (3.0, 1.0))
    room_taus: tuple[float, float] = (3.0, 0.5)
    room_weights: tuple[float, float] = (0.5, 0.5)
    x_min: float = -90.0
    x_max: float = -30.0
    _n_quad: int = 200

    means: tuple[float, ...] = field(init=False, repr=False)
    stds: tuple[float, ...] = field(init=False, repr=False)
    weights: tuple[float, ...] = field(init=False, repr=False)
    _d_nodes: tuple[np.ndarray, ...] = field(init=False, repr=False)
    _d_weights: tuple[np.ndarray, ...] = field(init=False, repr=False)
    _mu_p: tuple[np.ndarray, ...] = field(init=False, repr=False)
    _comp_cdf_bounds: tuple[tuple[float, float], ...] = field(init=False, repr=False)
    _norm_z: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        gl_x, gl_w = np.polynomial.legendre.leggauss(self._n_quad)
        anchor = np.asarray(self.anchor, dtype=float)
        d_nodes_list, d_weights_list, mu_p_list, bounds_list = [], [], [], []
        comp_masses = []
        for w, rm, tau in zip(self.room_weights, self.room_means, self.room_taus):
            r_center = float(np.linalg.norm(np.asarray(rm, dtype=float) - anchor))
            lo = max(1e-6, r_center - 9.0 * tau)
            hi = r_center + 9.0 * tau
            d = 0.5 * (hi - lo) * gl_x + 0.5 * (hi + lo)
            f_d = rice.pdf(d, r_center / tau, scale=tau)
            wt = 0.5 * (hi - lo) * gl_w * f_d
            mu_p = self.p0 - 10.0 * self.path_loss_exp * np.log10(d / self.d0)
            c_lo = float(norm.cdf((self.x_min - mu_p) / self.sigma) @ wt)
            c_hi = float(norm.cdf((self.x_max - mu_p) / self.sigma) @ wt)
            d_nodes_list.append(d)
            d_weights_list.append(wt)
            mu_p_list.append(mu_p)
            bounds_list.append((c_lo, c_hi))
            comp_masses.append(w * (c_hi - c_lo))

        norm_z = float(sum(comp_masses))
        # Exact truncated component moments on [x_min, x_max] via Gauss-Legendre in x
        x_q = 0.5 * (self.x_max - self.x_min) * gl_x + 0.5 * (self.x_max + self.x_min)
        wx_q = 0.5 * (self.x_max - self.x_min) * gl_w
        means, stds = [], []
        for idx in range(len(self.room_weights)):
            c_lo, c_hi = bounds_list[idx]
            z_m = c_hi - c_lo
            pdf_x = norm.pdf((x_q[:, None] - mu_p_list[idx][None, :]) / self.sigma) / self.sigma @ d_weights_list[idx]
            mu_m = float(np.sum(wx_q * x_q * pdf_x) / z_m)
            var_m = float(np.sum(wx_q * ((x_q - mu_m) ** 2) * pdf_x) / z_m)
            means.append(mu_m)
            stds.append(math.sqrt(max(var_m, 0.0)))

        object.__setattr__(self, "_d_nodes", tuple(d_nodes_list))
        object.__setattr__(self, "_d_weights", tuple(d_weights_list))
        object.__setattr__(self, "_mu_p", tuple(mu_p_list))
        object.__setattr__(self, "_comp_cdf_bounds", tuple(bounds_list))
        object.__setattr__(self, "_norm_z", norm_z)
        object.__setattr__(self, "means", tuple(means))
        object.__setattr__(self, "stds", tuple(stds))
        object.__setattr__(self, "weights", tuple(m / norm_z for m in comp_masses))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Simulate 2-D target positions -> distance -> log-normal RSS, cropped to [x_min, x_max]."""
        anchor = np.asarray(self.anchor, dtype=float)
        room_means = np.asarray(self.room_means, dtype=float)
        room_taus = np.asarray(self.room_taus, dtype=float)
        room_weights = np.asarray(self.room_weights, dtype=float)
        out = np.empty(n, dtype=float)
        filled = 0
        while filled < n:
            need = n - filled
            batch = max(need + 16, int(need * 1.05))
            comp = rng.choice(len(room_weights), size=batch, p=room_weights)
            pos = room_means[comp] + rng.normal(0.0, room_taus[comp, None], size=(batch, 2))
            d = np.linalg.norm(pos - anchor, axis=1)
            rss = (
                self.p0
                - 10.0 * self.path_loss_exp * np.log10(np.maximum(d, 1e-9) / self.d0)
                + rng.normal(0.0, self.sigma, size=batch)
            )
            valid = rss[(rss >= self.x_min) & (rss <= self.x_max)]
            take = min(len(valid), need)
            out[filled : filled + take] = valid[:take]
            filled += take
        return out

    def cdf(self, x: np.ndarray) -> np.ndarray:
        """Exact analytical CDF over [x_min, x_max] (0 below x_min, 1 above x_max)."""
        arr = np.asarray(x, dtype=float)
        flat = arr.ravel()
        out = np.zeros_like(flat)
        for w, wt, mu_p, (c_lo, c_hi) in zip(
            self.room_weights, self._d_weights, self._mu_p, self._comp_cdf_bounds
        ):
            raw = norm.cdf((flat[:, None] - mu_p[None, :]) / self.sigma) @ wt
            out += w * np.clip(raw - c_lo, 0.0, c_hi - c_lo)
        res = (out / self._norm_z).reshape(arr.shape)
        return float(res) if np.ndim(x) == 0 else res

    def bin_probs(self, n_bins: int, x_min: float | None = None, x_max: float | None = None) -> np.ndarray:
        """Exact integral of the RSS density in each of `n_bins` equal bins of [x_min, x_max]."""
        lo = self.x_min if x_min is None else float(x_min)
        hi = self.x_max if x_max is None else float(x_max)
        edges = np.linspace(lo, hi, n_bins + 1)
        c = self.cdf(edges)
        c[0], c[-1] = 0.0, 1.0
        return np.diff(c)

    def mode_assignment(self, x: np.ndarray) -> np.ndarray:
        """Index of the nearest mode centre for every sample."""
        d = np.abs(np.asarray(x)[:, None] - np.asarray(self.means)[None, :])
        return d.argmin(axis=1)


# Named targets.  "bimodal" is the original experiment.  "asymmetric" breaks the exact
# translation symmetry between the two modes (see experiments/01_entanglement_ablation).
# "rss_localization" models indoor RSS under a bimodal 2-D room prior and log-normal path loss.
TARGETS = {
    "bimodal": BimodalGaussian(),
    "asymmetric": BimodalGaussian(means=(-2.3, 1.7), stds=(0.35, 0.7), weights=(0.3, 0.7)),
    "rss_localization": LocalizationRSS(),
}
