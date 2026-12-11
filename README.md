## What's in this repository

| Experiment | Target | Purpose | Location |
|---|---|---|---|
| Baseline | 1-D bimodal Gaussian | Does a hybrid QGAN train correctly? Compared against MLP-small, MLP-large, and a circuit-free softmax control. | `results/` |
| 01 — Entanglement ablation | Bimodal + asymmetric Gaussian | Four CNOT topologies. Entanglement is necessary; beyond a linear chain, extra CNOTs add nothing measurable. | `experiments/01_entanglement_ablation/` |
| 02 — Localization target | RSS-based cooperative localization (log-normal path-loss, bimodal position prior) | Same four topologies on a domain-relevant target. Confirms the entanglement result transfers. The full topology's W1 is within one std of the sampling floor. | `experiments/02_localization_target/` |