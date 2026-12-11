### Target: `rss_localization` — 5 seeds (0–4), 2000 steps, mean ± sample std (ddof=1)

| Topology | CNOTs | Depth | Params | W1 ↓ | TV ↓ | high-quality ↑ | modes covered (min) | W1 std over last 20% ↓ |
|---|---|---|---|---|---|---|---|---|
| none | 0 | 8 | 32 | 3.361 ± 0.398 | 0.523 ± 0.071 | 0.985 ± 0.008 | 2 | 0.195 ± 0.069 |
| linear | 9 | 15 | 32 | 0.477 ± 0.163 | 0.078 ± 0.013 | 0.993 ± 0.002 | 2 | 0.152 ± 0.038 |
| circular | 12 | 20 | 32 | 0.485 ± 0.176 | 0.064 ± 0.017 | 0.995 ± 0.003 | 2 | 0.217 ± 0.064 |
| full | 18 | 21 | 32 | 0.374 ± 0.093 | 0.068 ± 0.020 | 0.994 ± 0.002 | 2 | 0.182 ± 0.049 |

Floors — sampling noise: W1 0.351, TV 0.018; ideal 16-bin generator: W1 0.342, TV 0.016.

Mode-0 (left) weight, target 0.5001: none 0.497 ± 0.014; linear 0.501 ± 0.011; circular 0.497 ± 0.009; full 0.501 ± 0.006

#### Losses and generator gradient norms (descriptive only — NOT evidence of distribution quality)

| Topology | G loss (last 200 steps) | D loss (last 200 steps) | ‖∇θ L_G‖ first 100 steps | ‖∇θ L_G‖ last 200 steps |
|---|---|---|---|---|
| none | 1.057 ± 0.009 | 0.522 ± 0.005 | 0.2730 ± 0.0983 | 0.2697 ± 0.0325 |
| linear | 0.694 ± 0.001 | 0.693 ± 0.000 | 0.1770 ± 0.0407 | 0.0116 ± 0.0044 |
| circular | 0.693 ± 0.000 | 0.693 ± 0.000 | 0.1765 ± 0.0741 | 0.0112 ± 0.0042 |
| full | 0.693 ± 0.000 | 0.693 ± 0.000 | 0.2378 ± 0.1332 | 0.0121 ± 0.0088 |

#### Per-seed final W1

| Topology | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| none | 2.910 | 3.354 | 3.646 | 3.041 | 3.856 |
| linear | 0.389 | 0.369 | 0.747 | 0.366 | 0.512 |
| circular | 0.770 | 0.431 | 0.524 | 0.322 | 0.377 |
| full | 0.457 | 0.379 | 0.469 | 0.249 | 0.318 |
