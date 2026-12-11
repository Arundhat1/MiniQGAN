# Experiment 1 – Effect of entanglement structure on a quantum generative model

*All results are exact noiseless statevector **simulations**. Nothing here was run on quantum hardware, and nothing
here says anything about hardware behaviour. No quantum advantage is claimed or implied.*

## 0. Summary

| Question | Answer from this experiment | Strength of evidence |
|---|---|---|
| Is entanglement needed to learn the target? | **Yes.** The no-entanglement circuit is worse than every entangled topology on all 5 seeds, on both targets. This is a *representational* limit: product distributions cannot get closer than TV 0.38 (bimodal) / 0.24 (asymmetric), and direct fits stall exactly at the product-of-marginals value. | Strong (large effect, mechanism verified analytically) |
| Does more connectivity than a linear chain help? | **No measurable benefit** at 4 qubits: linear / circular / full are statistically indistinguishable in W1 and TV on both targets, and all three reach TV ≈ 1e-11 in a direct (non-adversarial) fit. | Moderate: n = 5 seeds, CIs still allow differences of ≈ 0.03 in W1 |
| Does denser connectivity change gradient magnitudes? | **Yes, at random initialisation:** with 3 blocks, the variance of local-cost gradients shrinks ≈ 2^-n for circular and full (slope −0.88 for circular, −0.87 for full, n = 2–8) but not for linear/none. Linear reaches the same plateau at larger depth. | Moderate for the trend; mechanism (light cone) is a hypothesis, not tested |
| Are there barren plateaus? | **Not established.** The trend is a gradient-concentration signal over n ≤ 10 at one shallow depth; the slope flattens to ≈ −0.6 for n = 6–10. Training itself showed no vanishing-gradient failure. | See §6.5 |
| Is the bimodal target too simple to reveal differences? | **Partly.** It is simple enough that a linear chain suffices (all correlation lives among qubits 1–3) and a harder *asymmetric* target hit a **floor effect** (W1 at the grid floor), so neither target separates the entangled topologies. | Moderate |

## 1. Research question and motivation

> How does the entanglement topology of a parameterised quantum circuit affect its ability to learn probability
> distributions? Does increasing connectivity improve generative expressibility, or does it add optimisation
> difficulty without meaningful performance gains?

Entanglement is often assumed to be what makes quantum models powerful, but more CNOTs also mean more noise on
hardware, deeper circuits and, in some regimes, harder optimisation. This experiment isolates topology in the
smallest setting where the question is well-posed: same qubits, same rotations, same parameter count, only the CNOT
pattern changes. Entanglement is **not** equivalent to computational advantage; this experiment says nothing about
the latter.

## 2. Mathematical background

**Born machine.** The generator prepares |ψ(θ)⟩ = U(θ)|0…0⟩ and measures in the computational basis:
p_θ(k) = |⟨k|ψ(θ)⟩|², k ∈ {0,…,2ⁿ−1}, wire 0 being the most significant bit. Bin k is mapped to an interval of
[−4, 4] (width Δ = 0.5 for n = 4) plus uniform noise. Training uses the exact generator loss
L_G = Σ_k p_θ(k)·ℓ_k, whose gradient flows only through p_θ(k) (backprop; parameter-shift gives the same values).
This is unchanged from the baseline project.

**Product states.** If no entangling gate is used, |ψ⟩ = ⊗ᵢ|ψᵢ⟩ and p_θ(k) = Πᵢ pᵢ(bᵢ): a product of independent
Bernoulli bits. A run of RY·RX rotations on one qubit starting from |0⟩ is a single point on the Bloch sphere, and
only one number per qubit (P(bit = 1)) affects the measurement distribution. Hence the 32 nominal parameters of the
`none` circuit have an effective dimension of at most **n = 4**.

**Total correlation.** For a target pmf t with bit marginals tᵢ, C(t) = Σᵢ H(tᵢ) − H(t) = KL(t ‖ Πᵢ tᵢ) measures
how far t is from a product distribution. The KL-optimal product approximation is the product of marginals, so a
maximum-likelihood fit with a product circuit must stall at exactly that distribution.

**Quantities used to analyse circuits** (all computed from exact statevectors at θ ~ U[−π, π], the training init law):

* *Meyer–Wallach entanglement* Q = 2(1 − (1/n)Σᵢ Tr ρᵢ²); 0 for product states.
* *Expressibility* (Sim et al., 2019): KL divergence between the distribution of fidelities |⟨ψ(θ)|ψ(φ)⟩|² of random
  parameter pairs and the Haar law P(F) = (N−1)(1−F)^(N−2), N = 2ⁿ. Lower = closer to Haar. A finite-sample
  Haar-vs-Haar floor is reported because the estimate is noisy.
* *Jacobian rank*: rank of ∂p_θ/∂θ (16 × 32); at most 15 because probabilities sum to 1. It is the local dimension
  of the family of output distributions.
* *Direct-fit capacity*: best total-variation distance reached by maximising likelihood of the exact target bin
  masses (no discriminator). Separates **circuit capacity** from **GAN training dynamics**.
* *Gradient variance*: Var over random inits of ∂C/∂θ for a cost C. If Var ∝ 2^(s·n), then s = 0 means no
  concentration and s = −1 the generic Haar-like 2^-n scaling. A **barren plateau** is an *asymptotic* statement:
  exponential decay of this variance with system size (McClean et al., 2018). Two costs: *local* C = ⟨Z₀⟩ and
  *global* C = 1 − Σₖ√(tₖpₖ) (squared Hellinger distance to the target).

## 3. Circuit architectures

All circuits: 4 qubits, **4 rotation layers** (RY then RX on every qubit, 32 trainable angles) separated by **3
entangling blocks**. Only the content of an entangling block differs. CNOT order within a block is part of the
definition (CNOTs do not commute).

| Topology | CNOT pairs (control→target) per block | CNOTs (3 blocks) | Depth\* | Parameters |
|---|---|---|---|---|
| `none` | – | 0 | 8 | 32 |
| `linear` | (0,1) (1,2) (2,3) | 9 | 15 | 32 |
| `circular` (= original baseline ansatz) | (0,1) (1,2) (2,3) (3,0) | 12 | 20 | 32 |
| `full` | (0,1) (0,2) (0,3) (1,2) (1,3) (2,3) | 18 | 21 | 32 |

\*Depth is the longest gate path as computed by PennyLane (`qml.specs`), counting rotations; it is not simply
proportional to CNOT count because later rotations overlap earlier CNOTs on other qubits.

**Convention for `full`:** undirected all-to-all connectivity realised with one *directed* CNOT per unordered pair,
control = lower index, target = higher index, in lexicographic order. Other directions/orders give different
circuits; this choice is not claimed to be canonical.

```
none     q0 ─RY─RX─         q1 ─RY─RX─ …            (product state)
linear   q0─●           q0 is control only; chain spreads influence 0→1→2→3
         q1─X─●
         q2───X─●
         q3─────X
circular linear + (3→0) closes the ring (the only topology where wire 0 is also a target)
full     every pair once, control = lower index
```

Initial parameters θ₀ ~ U[−π, π] are drawn from the same RNG state for a given seed, independent of topology, so
the same seed gives identical θ₀, discriminator initialisation and real-data stream for all topologies (a
**paired** design).

## 4. Methodology

* **Targets.** `bimodal` (baseline): 0.5·N(−2, 0.5²) + 0.5·N(2, 0.5²). `asymmetric` (supplementary):
  0.3·N(−2.3, 0.35²) + 0.7·N(1.7, 0.7²), constructed to break the exact translation symmetry between modes.
* **Training.** Identical to the baseline: exact generator loss, finite-shot samples for the discriminator,
  discriminator MLP 1→16→16→1, Adam (β₁ = 0.5), batch 256, **lr_G = 0.002, lr_D = 0.01, 2000 steps**, seeds **0–4**.
  These learning rates were tuned for the baseline on `circular` using held-out dev seeds (100, 101); they were *not*
  re-tuned per topology in the primary comparison. A separate sensitivity check is in §6.6.
* **Metrics.** Final W1 and TV from 10 000 final samples against a fixed 10 000-sample real set, high-quality
  fraction, mode weights/coverage, W1 stability over the last 20% of training. Same code as the baseline
  (`src/evaluate.py`, untouched). Reference floors: sampling noise (real vs real) and the ideal 16-bin generator.
* **Statistics.** Mean ± *sample* std (ddof = 1) over seeds. Seeds are paired across topologies, so differences are
  computed per seed; the table reports the mean paired difference, a t-based 95% CI (n = 5) and the exact two-sided
  sign-flip p-value, whose **smallest possible value with 5 seeds is 0.0625**. No multiple-comparison correction;
  p-values are descriptive, effect sizes and CIs are primary.
* **Loss curves and gradient norms are descriptive** and are never used alone as evidence of distribution quality.
* **Static (training-free) analyses.** Meyer–Wallach (400 random θ), expressibility (3000 pairs, 75 bins), Jacobian
  rank (100 θ), direct fits (Adam lr 0.05, 1200 steps), gradient variance (200 inits per qubit-count point,
  100 per depth point, 100 for n = 9, 10; bootstrap CIs over inits).
* **Code changes** (small, behaviour-preserving): `src/quantum_generator.py` gained `topology=` (default `circular`,
  reproduces the original circuit) and `circuit_stats()`; `src/train.py` gained `entanglement`, `target` and a
  logged `g_grad_norm`; `src/data.py` gained a target registry; `src/tune.py` gained `--entanglement`; the qubit cap
  was raised from 6 to 10. `src/evaluate.py` is untouched. **Regression guard:** the refactored default code
  reproduces the baseline circular run (seed 0, 2000 steps) **bit-for-bit** (losses, W1, TV, θ, samples), a test
  checks the first 50 steps, and the baseline `results/` and `README.md` are byte-identical to their pre-experiment
  checksums.

**Predictions recorded before the runs** (stated in the working session, not committed to a file at the time):
(i) the no-entanglement circuit would fail because the target has correlation among its bits; (ii) extra
connectivity beyond a chain might add nothing because that correlation is confined to qubits 1–3. Both held. I also
expected the asymmetric target to be the "harder test"; it did not separate the entangled topologies (§6.3).

## 5. Pre-training structural facts about the targets

| | bimodal | asymmetric |
|---|---|---|
| Total correlation under binary encoding | 0.621 nats | 0.388 nats |
| TV to product of marginals | 0.454 | 0.327 |
| **Smallest TV over all product distributions** | **0.382** | **0.244** |
| Mode bit independent of the other 3 bits? | **Yes** (max conditional difference 3e-7) | No (0.23) |

In the bimodal target the two modes are exactly 8 bins apart with equal widths, so the mode-selecting bit is
independent of the within-mode shape. All bit marginals are 0.5, so the product-of-marginals is uniform. The
required correlation is entirely among the three low bits.

## 6. Results

### 6.1 Static circuit properties (4 qubits, 3 blocks; θ ~ U[−π, π])

| Topology | Meyer–Wallach Q | Expressibility KL (Haar floor 0.0063) | Jacobian rank (max 15) | Direct-fit TV, bimodal | Direct-fit TV, asymmetric |
|---|---|---|---|---|---|
| none | 0.000 ± 0.000 | 0.2015 | **4** | **0.4545** | **0.3273** |
| linear | 0.783 ± 0.123 | 0.0056 | 15 | 7e-12 | 7e-12 |
| circular | 0.826 ± 0.086 | 0.0074 | 15 | 7e-12 | 7e-12 |
| full | 0.781 ± 0.119 | 0.0089 | 15 | 7e-12 | 7e-12 |

(Direct fits: 5 restarts for bimodal, **3** for asymmetric; all restarts agree to ~1e-12.)

* `none` is exactly entanglement-free (Q = 0), has an effective dimension of 4, and its best fit equals the
  product-of-marginals TV computed independently in §5 (0.4545 and 0.3273): a consistency check.
* All entangling topologies have the full local dimension 15 and can represent both targets exactly. The three
  expressibility values lie at or just above the Haar sampling floor and their ordering (linear < circular < full)
  is within estimation noise; **I do not interpret it.** More CNOTs did **not** produce more typical entanglement.

### 6.2 Training, bimodal target (5 seeds)

| Topology | W1 ↓ | TV ↓ | high-quality ↑ | W1 std, last 20% |
|---|---|---|---|---|
| none | 0.370 ± 0.024 | 0.550 ± 0.066 | 0.987 | 0.021 |
| linear | 0.058 ± 0.009 | 0.067 ± 0.033 | 0.995 | 0.024 |
| circular | 0.068 ± 0.018 | 0.089 ± 0.008 | 0.995 | 0.026 |
| full | 0.056 ± 0.009 | 0.070 ± 0.019 | 0.997 | 0.021 |

Floors: sampling W1 0.022 / TV 0.012; ideal 16-bin generator W1 0.044 / TV 0.011. Circular W1 equals the baseline
README value (0.068; its std 0.016 used ddof = 0). Mode weights: all topologies ≈ 0.50.

Paired differences (A − B; negative = A better):

| A vs B | metric | mean Δ | 95% CI | seeds A better | p |
|---|---|---|---|---|---|
| none vs full | W1 | +0.314 | [+0.274, +0.354] | 0/5 | 0.062 |
| none vs full | TV | +0.480 | [+0.409, +0.552] | 0/5 | 0.062 |
| linear vs circular | W1 | −0.010 | [−0.034, +0.014] | 3/5 | 0.375 |
| linear vs full | W1 | +0.002 | [−0.004, +0.008] | 1/5 | 0.438 |
| circular vs full | W1 | +0.012 | [−0.011, +0.035] | 2/5 | 0.375 |
| circular vs full | TV | +0.019 | [−0.005, +0.043] | 0/5 | 0.062 |

The `none` gap is far outside the noise (p is the n = 5 minimum; the CI is the meaningful evidence). Among entangled
topologies every CI contains zero. "Circular worse than full in TV on 5/5 seeds" is suggestive, but it is one of
many comparisons, p is only 0.0625, W1 does not agree (2/5), and the asymmetric target does not reproduce it (1/5).
**I treat it as unconfirmed.** Circular's two weaker seeds (3, 4: W1 0.085, 0.091) also appear in the baseline.

`distributions_bimodal.png`, `training_curves_bimodal.png`, `final_bimodal.png` (in `figures/`).

### 6.3 Training, asymmetric target (supplementary, same protocol)

| Topology | W1 ↓ | TV ↓ | mode-0 weight (target 0.30) |
|---|---|---|---|
| none | 0.453 ± 0.058 | 0.381 ± 0.017 | 0.376 ± 0.014 |
| linear | 0.052 ± 0.020 | 0.094 ± 0.017 | 0.295 ± 0.009 |
| circular | 0.052 ± 0.016 | 0.103 ± 0.035 | 0.299 ± 0.008 |
| full | 0.052 ± 0.006 | 0.092 ± 0.037 | 0.297 ± 0.007 |

Floors: sampling W1 0.032 / TV 0.011; ideal 16-bin W1 **0.054** / TV 0.015. Every entangled topology's W1 (0.052)
is at or below the grid floor: **W1 is saturated and cannot rank them**, because the left mode (σ = 0.35) is narrower
than one bin (0.5). TV is above its floor (≈ 0.09–0.10 vs 0.015) but the differences between topologies
(paired CIs ≈ ±0.03) are within noise. All paired entangled comparisons have CIs containing zero (none vs full: W1
+0.401 [+0.326, +0.476], 0/5, p = 0.062).

### 6.4 Loss curves and generator gradient norms during training (descriptive)

| Topology | G loss (last 200) | D loss (last 200) | ‖∇θ L_G‖ first 100 steps | ‖∇θ L_G‖ last 200 steps |
|---|---|---|---|---|
| none | 1.064 ± 0.007 | 0.520 ± 0.008 | 0.302 | 0.290 |
| linear | 0.694 | 0.693 | 0.212 | 0.0145 |
| circular | 0.693 | 0.693 | 0.216 | 0.0170 |
| full | 0.693 | 0.693 | 0.281 | 0.0146 |

Reading these correctly matters. The entangled circuits end near ln 2 with small gradients because the discriminator
has stopped separating real from generated data (equilibrium); the generator gradient is proportional to what the
discriminator can still distinguish. The `none` circuit keeps *large* gradients because it has *not* converged:
the discriminator keeps winning. **Small late-training gradients here indicate convergence, not a barren plateau;
and loss at ln 2 does not by itself prove quality** (it could also mean an uninformative discriminator), which is why
W1/TV carry the conclusions. Initial-phase gradient norms (≈ 0.2–0.3) do not differ meaningfully across
topologies given the seed spread. See `grad_norms_bimodal.png`.

### 6.5 Barren-plateau diagnostics (random initialisation)

Slope s of log₂ Var[∂C/∂θ₀,₀,₀] versus n, depth 3 (95% bootstrap CI over initialisations):

| Topology | local cost, n = 2–8 | local, n = 4–8 | global cost, n = 2–8 |
|---|---|---|---|
| none | +0.02 [−0.02, +0.05] | +0.00 | −0.26 |
| linear | −0.15 [−0.20, −0.09] | −0.00 [−0.10, +0.09] | −0.44 |
| circular | −0.88 [−0.98, −0.80] | −0.73 [−0.90, −0.59] | −0.81 |
| full | ≈ −0.87 (CI in `results/bp_summary.md`) | | ≈ −0.36 |

Extension to n = 9, 10 (circular, full; 100 inits per added point): local slope over n = 6–10 is −0.63
[−0.82, −0.45] (circular) and −0.58 [−0.78, −0.42] (full): still decreasing, but shallower than over n = 2–8.
Depth scan at n = 6: local-cost variance falls with depth and **plateaus (≈ 7–9 × 10⁻³ for L ≥ 5)** rather than
decaying indefinitely; `linear` starts higher and reaches the same plateau by L ≈ 8. An all-parameter average
(mean squared gradient over every θ) gives local slopes −0.99 (circular), −0.95 (full), agreeing with the probe
parameter; for `none`/`linear` that average is diluted because many gradients are structurally zero, so the probe
parameter is the cleaner measurement there.

**What this does and does not show**

* Supported: at fixed depth 3, denser connectivity (circular, full) makes a nominally *local* cost behave like a
  *global* one, with gradient variance shrinking about as 2⁻ⁿ over n ≤ 8; linear and no entanglement do not show
  this. The linear-reaches-the-same-plateau-at-greater-depth observation is **consistent with** a light-cone
  explanation (information from other qubits reaches the measured qubit only after enough CNOT layers). That
  mechanism is a hypothesis; I did not test it directly.
* **Not** supported: a claim of a barren plateau. That requires evidence of exponential decay persisting as the system
  grows. Here n ≤ 10, one shallow depth (the regime where hardware-efficient local-cost circuits are generally
  expected to be trainable), a single probe parameter, two costs, and slopes that flatten at larger n. Global-cost
  slopes are noisy and inconsistent across topologies (circular −0.81 vs full ≈ −0.36); I have no explanation.
* The GAN trained successfully on all entangled topologies. Gradient concentration at initialisation did not translate
  into a training failure at 4 qubits, and I make no claim about larger systems.

### 6.6 Sensitivity to the generator learning rate (reported separately)

lr_G ∈ {0.001, 0.002, 0.005} was screened per topology on dev seeds (100, 101; 1000 steps; mean tail W1:
none 0.526/0.540/0.399, linear 0.118/0.083/0.095, circular 0.074/0.065/0.093, full 0.172/0.082/0.078).
Topologies whose dev optimum differed from 0.002 (none, full → 0.005) were re-run on seeds 0–4:

| Topology | lr_G | W1 | TV | paired ΔW1 vs lr_G = 0.002 [95% CI] | p |
|---|---|---|---|---|---|
| none | 0.002 | 0.370 ± 0.024 | 0.550 | – | – |
| none | 0.005 | 0.496 ± 0.229 | 0.540 | +0.126 [−0.139, +0.391] | 0.188 |
| full | 0.002 | 0.056 ± 0.009 | 0.070 | – | – |
| full | 0.005 | 0.073 ± 0.031 | 0.089 | +0.017 [−0.017, +0.050] | 0.375 |

The dev-seed "optima" did not transfer (two dev seeds are a noisy basis). The shared protocol learning rate therefore
did not unfairly disadvantage the non-circular topologies, and the qualitative conclusions do not depend on it.
Only the bimodal target and these two topologies were re-run; the learning rate was not re-tuned for the asymmetric
target.

## 7. Statistical limitations

* **5 seeds.** Minimum attainable p = 0.0625; CIs for entangled-vs-entangled differences span ≈ ±0.03 in W1, so
  differences of that size are **not excluded**. The conclusion is "no detectable difference", not "no difference".
* Seed-to-seed spread (e.g. circular W1 0.054–0.091) is as large as any between-topology difference.
* Metrics are noisy: 10 000 samples gives a W1 sampling floor of 0.022 (0.032 for the asymmetric target); W1 is
  saturated at the grid floor for the asymmetric target.
* Twelve+ paired comparisons, no correction; p-values are descriptive.
* Learning rates were tuned on circular (baseline); §6.6 checks, with limited power, that this does not drive the result.
* Gradient-variance estimates have ≈ 7–10% relative uncertainty per point at 200 inits (more at 100); bootstrap CIs
  cover sampling over initialisations only, not the choice of probe parameter, cost, depth or init distribution.

## 8. Interpretation

1. **Entanglement is necessary here, for a classical-correlation reason.** The target's bits are correlated; a product
   state's outputs are product distributions; hence `none` cannot represent it (TV ≥ 0.38). The failure shows up as the
   discriminator winning during training and as flat-topped, wrongly-sized blocks in the generated histogram.
2. **Beyond a chain, extra connectivity bought nothing measurable.** At 4 qubits, a linear chain already attains full
   local dimension and exact representability; circular and full add CNOTs and depth without improving expressibility,
   typical entanglement, or final distribution quality.
3. **Connectivity trades against gradient magnitude at initialisation.** This is the one place the topology
   mattered, and it points the *opposite* way from the naive "more connected = better": denser circuits had smaller
   local-cost gradient variance as n grew. Whether this becomes a trainability problem is outside what 4-qubit
   training can show.
4. **Both targets are too easy to rank entangled topologies.** Neither requires long-range correlations, the
   asymmetric target hits the resolution floor, and the 16-bin grid caps measurable fidelity.

## 9. Limitations and future experiments

* Simulator only: no shot noise in the generator gradient (exact probabilities), no hardware noise. Under noise,
  extra CNOTs may be actively harmful; that is untested.
* Single circuit size (4 qubits), one rotation set (RY, RX), one CNOT direction/order per topology, CNOT-only entanglers.
* Binary encoding aligns with the target's structure (mode bit = MSB); a Gray-code or interleaved encoding would change
  which qubits need to be entangled.
* The light-cone hypothesis is untested; a direct test would compute the operator-support growth for each topology.
* Suggested next steps: (a) more seeds (≥ 20) for power; (b) targets with long-range correlations in the encoding
  (e.g. modes that straddle bit boundaries, or higher-dimensional targets at 6–8 qubits) and finer grids so the grid
  floor is not binding; (c) scaling studies of gradient variance in depth *and* n with several cost functions and all
  parameters; (d) other entanglers (CZ, parameterised two-qubit gates) and non-sequential full-connectivity orderings;
  (e) a shot-based (REINFORCE-type) generator gradient; (f) noisy simulation.

## 10. Reproduction, deviations and record of configurations

```bash
# from MiniQGAN/
bash experiments/01_entanglement_ablation/run_all.sh                    # all training runs (long; run per topology)
python experiments/01_entanglement_ablation/analyze_training.py        # tables, paired tests, figures
python experiments/01_entanglement_ablation/static_analysis.py --part structure
python experiments/01_entanglement_ablation/static_analysis.py --part expressibility
python experiments/01_entanglement_ablation/static_analysis.py --part fit --target bimodal
python experiments/01_entanglement_ablation/static_analysis.py --part fit --target asymmetric --restarts 3
python experiments/01_entanglement_ablation/static_analysis.py --part bp_n --n-init 200
python experiments/01_entanglement_ablation/static_analysis.py --part bp_n_ext --n-init 100
python experiments/01_entanglement_ablation/static_analysis.py --part bp_depth --n-init 100
python experiments/01_entanglement_ablation/analyze_bp.py
python -m src.tune --model quantum --entanglement <topo> --lr-g 0.001 0.002 0.005 --lr-d 1e-2 --seeds 100 101 --steps 1000
python -m src.train --model quantum --entanglement none --tag none --lr-g 0.005 --seeds 0 1 2 3 4 --out experiments/01_entanglement_ablation/results/lr_sensitivity/bimodal_tuned   # likewise: full
python experiments/01_entanglement_ablation/analyze_lr_sensitivity.py
python -m pytest -q                                                       # 63 tests
```

Seeds: training 0–4; dev/tuning 100, 101; static analyses use fixed NumPy seeds (expressibility 0, gradient
variance 123, direct-fit restarts 1000+). Real-evaluation sets: seeds 12345 (in-training) and 54321 (final).
Environment: Python 3.12.3, PennyLane 0.45.1, PyTorch 2.15.0 (CPU), NumPy 2.5.4.

**Deviations and incidents (all disclosed):**

1. Console figures printed during runs use 5000-sample evaluations and are not comparable to the tables, which use
   10 000 samples; only the tables are reported here.
2. Two training commands exceeded the sandbox's 300 s limit and were killed (asymmetric `linear`; `full` at
   lr_G = 0.005). Each run is saved atomically at completion; I verified the saved files (2000 steps, finite
   losses, 10 000 final samples, correct configuration) and re-ran only the missing seeds (asymmetric `linear`
   seeds 3, 4) with identical code and seeds. Sandbox file timestamps are unreliable (the clock is non-monotonic) and
   were not used as evidence.
3. Direct fits for the asymmetric target used 3 restarts instead of 5 (time limit); the bimodal fits show
   restarts agree to ~1e-12.
4. Gradient-variance sample sizes differ by scan (200 / 100 / 100); n = 9, 10 only for circular and full.
5. Std is the sample std (ddof = 1); the baseline README used ddof = 0 (hence 0.016 vs 0.018 for the same data).
6. A first version of the baseline-reproduction unit test failed because it used a different evaluation schedule
   (evaluation consumes random numbers); the test was corrected, not the code, and the full 2000-step bit-identical
   regression had passed beforehand.
7. The `none` topology's best fit and the product bound are limits of *this* binary encoding.

Files: `results/{bimodal,asymmetric}/*.npz` (40 primary runs), `results/lr_sensitivity/`, `results/summary_*.{md,json}`,
`results/paired_*.md`, `results/static_*.json`, `results/bp_summary.md`, `figures/*.png`.