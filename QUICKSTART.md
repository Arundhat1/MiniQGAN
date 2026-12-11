# Quickstart

## Setup (5 min, first time only)
Python 3.11 or 3.12. From the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install scipy
```

(On macOS/Linux, activate with `source .venv/bin/activate`.)

## Verify Installation

```bash
pytest -q
```

## Train Models

Baseline (`bimodal` target, quantum vs. classical):

```bash
python -m src.train --model quantum classical --seeds 0 1 2 3 4 --steps 2000 --out results
python -m src.evaluate --results results
```

RSS localization target (`rss_localization`, four entanglement topologies):

```bash
python -m src.train --model quantum --entanglement none --tag none --target rss_localization --seeds 0 1 2 3 4 --steps 2000 --out experiments/02_localization_target/results/rss_localization
python -m src.train --model quantum --entanglement linear --tag linear --target rss_localization --seeds 0 1 2 3 4 --steps 2000 --out experiments/02_localization_target/results/rss_localization
python -m src.train --model quantum --entanglement circular --tag circular --target rss_localization --seeds 0 1 2 3 4 --steps 2000 --out experiments/02_localization_target/results/rss_localization
python -m src.train --model quantum --entanglement full --tag full --target rss_localization --seeds 0 1 2 3 4 --steps 2000 --out experiments/02_localization_target/results/rss_localization
python experiments/02_localization_target/analyze_training.py --target rss_localization
```
