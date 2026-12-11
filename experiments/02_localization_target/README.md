# Experiment 02: Indoor RSS Localization Target (`rss_localization`)

## Physical Model and Target Derivation

This experiment evaluates the four MiniQGAN entanglement topologies (`none`, `linear`, `circular`, `full`) on a physically grounded 1-D target modeling received signal strength (RSS) distributions for indoor cooperative localization under the standard log-normal path-loss model:

$$P_{ij} = P_0 - 10\,n\,\log_{10}\!\left(\frac{d_{ij}}{d_0}\right) + X_\sigma, \qquad X_\sigma \sim \mathcal{N}(0, \sigma^2)$$

Rather than constructing a synthetic Gaussian mixture in RSS space, the target (`LocalizationRSS` in `src/data.py`) is derived analytically from a 2-D spatial position prior:

1. **2-D position prior (two rooms separated by a wall):** The target's 2-D position $\mathbf{p} \in \mathbb{R}^2$ is a 50/50 mixture of two isotropic 2-D Gaussians centered in two rooms relative to a fixed anchor at $\mathbf{a} = (0.0, 0.0)\text{ m}$:
   - **Room 0 (far room):** $\boldsymbol{\mu}_0 = (30.0, 10.0)\text{ m}$, $R_0 = \|\boldsymbol{\mu}_0 - \mathbf{a}\|_2 = \sqrt{1000} \approx 31.62\text{ m}$, $\tau_0 = 3.0\text{ m}$, prior weight $w_0 = 0.5$.
   - **Room 1 (near room):** $\boldsymbol{\mu}_1 = (3.0, 1.0)\text{ m}$, $R_1 = \|\boldsymbol{\mu}_1 - \mathbf{a}\|_2 = \sqrt{10} \approx 3.16\text{ m}$, $\tau_1 = 0.5\text{ m}$, prior weight $w_1 = 0.5$.
2. **Exact distance distribution:** For an isotropic 2-D Gaussian $\mathbf{p} \mid m \sim \mathcal{N}(\boldsymbol{\mu}_m, \tau_m^2 I_2)$, the Euclidean distance $d = \|\mathbf{p} - \mathbf{a}\|_2$ follows a $\text{Rice}(R_m, \tau_m)$ distribution.
3. **Log-normal path-loss + shadowing:** Conditional on $d$, $P \mid d \sim \mathcal{N}(P_0 - 10 n \log_{10}(d / d_0),\, \sigma^2)$ with indoor parameters $P_0 = -30.0\text{ dBm}$, $n = 3.0$, $\sigma = 4.0\text{ dB}$, $d_0 = 1.0\text{ m}$.
4. **Cropping to indoor range:** The distribution is truncated to the standard indoor RSS range $[-90.0, -30.0]\text{ dBm}$ (outside mass is $< 4.1 \times 10^{-4}$). The CDF and 16-bin probabilities are evaluated via exact 200-point Gauss–Legendre quadrature over the Rice distance PDF convolved with `scipy.stats.norm`.

### Fixed Target & Training Parameters (Pre-Registered)

| Parameter | Value |
|---|---|
| Target registry key | `rss_localization` (`LocalizationRSS`) |
| Reference power $P_0$ | `-30.0 dBm` |
| Path-loss exponent $n$ | `3.0` |
| Shadowing std $\sigma$ | `4.0 dB` |
| Reference distance $d_0$ | `1.0 m` |
| Anchor position $\mathbf{a}$ | `(0.0, 0.0) m` |
| Room 0 center $\boldsymbol{\mu}_0$, std $\tau_0$, weight $w_0$ | `(30.0, 10.0) m`, `3.0 m`, `0.5` |
| Room 1 center $\boldsymbol{\mu}_1$, std $\tau_1$, weight $w_1$ | `(3.0, 1.0) m`, `0.5 m`, `0.5` |
| RSS support $[x_{\min}, x_{\max}]$ | `[-90.0, -30.0] dBm` |
| Truncated mode means (far, near) | `(-74.997, -45.011) dBm` |
| Truncated mode stds (far, near) | `(4.184, 4.494) dB` |
| Truncated mode weights | `(0.5001, 0.4999)` |
| 16-bin TV to product of marginals | `0.4155` |
| MSB=0 vs MSB=1 conditional PMF max diff | `0.0189` |
| Model / ansatz | `quantum` (`n_qubits=4`, `n_layers=3`, `32` params) |
| Topologies tested | `none`, `linear`, `circular`, `full` |
| Training budget & seeds | `2000` steps, `batch_size=256`, `lr_g=0.002`, `lr_d=0.01`, seeds `0..4` (paired) |

---

## Pre-Registration (Recorded Before Running Experiments)

- **Prediction:** Because the RSS distribution under the bimodal position prior has the same mode-bit independence as the original bimodal Gaussian at MSB=0, we predict the four topologies will show the same pattern as the bimodal-Gaussian experiment: no-entanglement fails badly, and linear/circular/full are statistically indistinguishable in W1/TV.
- **Pass/Fail Criterion:** Paired 95% CI of W1 differences between `linear`, `circular`, and `full` contains `0` $\rightarrow$ prediction confirmed.
- **Pre-Registered Disconfirmation Criterion:** Any paired CI between `linear`, `circular`, and `full` excludes `0` with $p < 0.05$ (or the smallest attainable exact two-sided sign-flip $p = 0.0625$ for $n = 5$ paired seeds) $\rightarrow$ prediction refuted, investigate.

---

## Results

All four topologies (`none`, `linear`, `circular`, `full`) were trained for `2000` steps across paired seeds `0–4` using `src/train.py` and evaluated with [analyze_training.py](analyze_training.py). Outputs are stored in `results/` and plotted in `figures/`.

### Summary Metrics (Mean ± Sample Std over 5 Seeds, 10,000 Final Samples)

| Topology | CNOTs | Depth | Params | W1 (dB) ↓ | TV ↓ | High-quality ↑ | Modes covered (min) | W1 std (last 20%) ↓ |
|---|---:|---:|---:|---|---|---|---|---|
| `none` | 0 | 8 | 32 | `3.361 ± 0.398` | `0.523 ± 0.071` | `0.985 ± 0.008` | `2` | `0.195 ± 0.069` |
| `linear` | 9 | 15 | 32 | `0.477 ± 0.163` | `0.078 ± 0.013` | `0.993 ± 0.002` | `2` | `0.152 ± 0.038` |
| `circular` | 12 | 20 | 32 | `0.485 ± 0.176` | `0.064 ± 0.017` | `0.995 ± 0.003` | `2` | `0.217 ± 0.064` |
| `full` | 18 | 21 | 32 | `0.374 ± 0.093` | `0.068 ± 0.020` | `0.994 ± 0.002` | `2` | `0.182 ± 0.049` |

- **Reference floors:** Sampling noise `W1 = 0.351 dB`, `TV = 0.018`; ideal 16-bin piecewise-constant generator `W1 = 0.342 dB`, `TV = 0.016`.
- **Mode-0 (far room) weight (target `0.5001`):** `none` `0.497 ± 0.014`; `linear` `0.501 ± 0.011`; `circular` `0.497 ± 0.009`; `full` `0.501 ± 0.006`.

### Paired Same-Seed Comparisons (t-based 95% CI, $n = 5$, $\Delta = A - B$)

| Comparison (A vs B) | Metric | Mean Δ | 95% CI | Seeds A better | Exact sign-flip $p$ |
|---|---|---:|---|---:|---:|
| `none` vs `linear` | W1 | `+2.885` | `[+2.493, +3.276]` | 0/5 | `0.0625` |
| `none` vs `linear` | TV | `+0.446` | `[+0.356, +0.536]` | 0/5 | `0.0625` |
| `none` vs `circular` | W1 | `+2.877` | `[+2.258, +3.495]` | 0/5 | `0.0625` |
| `none` vs `circular` | TV | `+0.459` | `[+0.373, +0.546]` | 0/5 | `0.0625` |
| `none` vs `full` | W1 | `+2.987` | `[+2.482, +3.493]` | 0/5 | `0.0625` |
| `none` vs `full` | TV | `+0.456` | `[+0.372, +0.539]` | 0/5 | `0.0625` |
| `linear` vs `circular` | W1 | `-0.008` | `[-0.298, +0.282]` | 2/5 | `0.9375` |
| `linear` vs `circular` | TV | `+0.014` | `[-0.016, +0.044]` | 2/5 | `0.3750` |
| `linear` vs `full` | W1 | `+0.102` | `[-0.074, +0.279]` | 2/5 | `0.2500` |
| `linear` vs `full` | TV | `+0.010` | `[-0.016, +0.036]` | 3/5 | `0.5000` |
| `circular` vs `full` | W1 | `+0.110` | `[-0.030, +0.251]` | 0/5 | `0.0625` |
| `circular` vs `full` | TV | `-0.004` | `[-0.023, +0.016]` | 4/5 | `0.5625` |

### Pre-Registration Honesty Check: Was the Prediction Confirmed?

**Yes — the pre-registered prediction was confirmed under our pre-registered pass/fail criterion.**

1. **Product-state failure (`none`):** Without entanglement, the 4-qubit generator fails badly (`W1 = 3.361 ± 0.398 dB`, `TV = 0.523 ± 0.071`) despite matching the coarse left/right mode split (`0.497`), because product states cannot represent the intra-mode bit correlations required to shape the log-normal/Rice modes (`tv_to_product_of_marginals = 0.4155`). Every entangling topology outperforms `none` on all `5/5` seeds with paired 95% CIs far above zero (`+2.258` to `+3.495 dB` in W1; `+0.356` to `+0.546` in TV).
2. **Entangling topologies (`linear`, `circular`, `full`):** All six pairwise 95% CIs among `linear`, `circular`, and `full` in both W1 and TV contain `0` (so the pre-registered disconfirmation criterion—any CI excluding `0`—was not triggered). As an honest nuance, `full` achieved lower final W1 than `circular` on `5/5` paired seeds (`mean Δ = +0.110 dB`, `p = 0.0625`, 95% CI `[-0.030, +0.251]`), whereas `circular` had slightly lower TV than `full` on `4/5` seeds (`mean Δ = -0.004`, `[-0.023, +0.016]`, `p = 0.5625`), consistent with statistical indistinguishability at `n = 5` seeds near the `0.351 dB` sampling floor. No quantum advantage is claimed on this 1-D discretized benchmark.

### Figures

- `figures/distributions_rss_localization.png` — generated vs. analytical Rice+log-normal RSS densities across all 5 seeds
- `figures/training_curves_rss_localization.png` — generator/discriminator loss curves and W1 trajectories
- `figures/grad_norms_rss_localization.png` — generator gradient norms during training
- `figures/final_rss_localization.png` — per-seed final W1 and TV against sampling and 16-bin grid floors

### Connection to Cooperative RSS Localization Research

In Prof. Bodhibrata Mukhopadhyay's research on RSS-based cooperative localization under unknown transmit power and log-normal shadowing (e.g., Li, Mukhopadhyay, Xu, and Alouini, *IEEE Transactions on Wireless Communications*, 2024; Li, Mukhopadhyay, and Alouini, *IEEE Transactions on Vehicular Technology*, 2025), non-convex measurement likelihoods and multi-room spatial ambiguity produce strongly non-Gaussian, multimodal RSS and posterior distributions that challenge unimodal Gaussian approximations. Replacing the synthetic `BimodalGaussian` benchmark with an analytically derived RSS distribution (`LocalizationRSS`) grounds this QGAN entanglement ablation in a realistic wireless localization likelihood structure: because the two rooms cleanly partition at the `MSB = 0` boundary (`-60 dBm`) while requiring intra-mode correlation across qubits, minimal nearest-neighbor (`linear`) entanglement already suffices to capture the multimodal RSS density without requiring all-to-all (`full`) connectivity.

