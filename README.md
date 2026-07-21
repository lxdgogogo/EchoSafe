# EchoSafe

This repository provides a minimal example implementation of EchoSafe, a graph anomaly detection model that limits noisy information propagation through iterative edge reliability estimation, an anti-echo gate, and residual selection.

## Installation

EchoSafe requires Python 3.5 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Data

Place graph data under `data/`, or provide a custom directory with `--data-root`. Each graph should include node features, labels, and train/validation/test splits.

## Usage

```bash
echosafe \
  --dataset reddit \
  --epochs 20 \
  --device auto \
  --verbose
```

Results are saved as JSON files under `results/`. Run `echosafe --help` to view all options.
