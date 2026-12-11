## What's in this repository

| Experiment | Target | Purpose | Location |
|---|---|---|---|
| Baseline | 1-D bimodal Gaussian | Does a hybrid QGAN train correctly? Compared against MLP-small, MLP-large, and a circuit-free softmax control. | `results/` |
| 01 — Entanglement ablation | Bimodal + asymmetric Gaussian | Four CNOT topologies. Entanglement is necessary; beyond a linear chain, extra CNOTs add nothing measurable. | `experiments/01_entanglement_ablation/` |
| 02 — Localization target | RSS-based cooperative localization (log-normal path-loss, bimodal position prior) | Same four topologies on a domain-relevant target. Confirms the entanglement result transfers. The full topology's W1 is within one std of the sampling floor. | `experiments/02_localization_target/` |
# MiniQGAN

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-64%20passing-brightgreen)]()
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)]()

A small, reproducible QGAN built with PennyLane + PyTorch, benchmarked against classical controls, and extended to RSS-based cooperative localization. **No quantum-advantage claim**; the project explicitly shows where it does *not* appear.

**Quickstart:** [jump to the 15-minute reproduction guide](#reproduce-this)

**What you can verify in 15 minutes:**
- The baseline QGAN trains and matches the classical softmax control (`README.md` §7)
- The entanglement ablation runs on 4 topologies × 5 seeds and confirms entanglement is necessary, extra connectivity is not (`experiments/01_entanglement_ablation/README.md`)
- The same conclusion transfers to an RSS-localization target from Prof. Mukhopadhyay's published research (`experiments/02_localization_target/README.md`)

---
