| Generator | G params | final W1 ↓ | final TV ↓ | high-quality frac ↑ | mode-0 weight (target 0.50) | min modes covered (of 2) | W1 std over last 20% ↓ |
|---|---|---|---|---|---|---|---|
| Categorical control (no circuit) | 16 | 0.059 ± 0.015 | 0.101 ± 0.013 | 0.992 ± 0.002 | 0.498 ± 0.009 | 2 | 0.022 ± 0.003 |
| Classical G (large) | 321 | 0.227 ± 0.064 | 0.312 ± 0.102 | 0.987 ± 0.002 | 0.506 ± 0.011 | 2 | 0.065 ± 0.036 |
| Classical G (small) | 33 | 0.258 ± 0.042 | 0.372 ± 0.037 | 0.949 ± 0.008 | 0.504 ± 0.028 | 2 | 0.017 ± 0.017 |
| Quantum G | 32 | 0.063 ± 0.011 | 0.090 ± 0.012 | 0.995 ± 0.002 | 0.496 ± 0.005 | 2 | 0.025 ± 0.007 |

Mean ± std over 5 seeds (10 000 samples each).
Sampling-noise floor (real vs real): W1 = 0.022, TV = 0.012.
16-bin grid floor (ideal piecewise-constant generator): W1 = 0.044, TV = 0.011.
Ansatz expressivity (direct fit to the 16 target bin masses, best of 4 restarts, 32 params): TV(p_theta, target) = 0.0000.
