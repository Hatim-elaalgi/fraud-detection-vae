# Setup

## Requirements

Python **3.11+** (declared in `pyproject.toml`; `typing.Self` is used, which requires 3.11).

## Install

```bash
make setup         # python -m venv .venv + upgrade pip
make install       # runtime dependencies
make install-dev   # training / notebooks / MLflow / Kaggle
```

> **Platform note.** The Makefile sets `PYTHON := $(VENV)/Scripts/python.exe`, a Windows layout. On
> Linux or macOS, change it to `$(VENV)/bin/python` or run the underlying commands directly.

Without `make`:

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### What the two requirement sets contain

`requirements.txt` is the **runtime** set — deliberately minimal and CPU-only, sized for free
hosting (Streamlit Community Cloud, Hugging Face Spaces). It pulls torch from the PyTorch CPU index
(`--extra-index-url https://download.pytorch.org/whl/cpu`) to avoid downloading CUDA wheels that
hosting cannot use.

| Package | Purpose |
|---|---|
| `torch>=2.2` | VAE and LSTM-AE inference |
| `scikit-learn`, `scipy`, `joblib` | Isolation Forest |
| `pandas`, `numpy`, `pyarrow` | Data (parquet) |
| `shap>=0.43` | Explainability |
| `matplotlib`, `plotly`, `streamlit` | Dashboard |

`requirements-dev.txt` adds training-time tooling — MLflow, Kaggle API, notebooks, GPU builds.

## Datasets

```bash
make data-kaggle     # Kaggle Credit Card Fraud  -> Isolation Forest, VAE
make data-paysim     # PaySim                    -> LSTM-AE
make data-ieee       # IEEE-CIS
make data-all        # all of the above
```

Equivalent to `python -m src.data.download_kaggle_ccf`, etc.

Kaggle downloads need API credentials in `~/.kaggle/kaggle.json`
(Kaggle → Account → Create New API Token), `chmod 600` on Unix.

Data lands under the paths in `configs/default.yaml`:

```
data/raw/         downloaded originals
data/processed/   after preprocessing
data/sequences/   LSTM windows
```

These are gitignored. **`data/demo/kaggle_demo.parquet` is committed**, so the dashboard runs with
no downloads at all.

## Training

```bash
python -m src.training.train_iforest
python -m src.training.train_vae
python -m src.training.train_lstm_ae
```

Each script merges `configs/default.yaml` with its model YAML and writes to `checkpoints/<model>/`.

Trained checkpoints for all three models are **already committed**, so training is only needed to
reproduce or modify results.

### GPU

`configs/default.yaml` sets `device.use_cuda: true` with `gpu_name: "GTX 1650 Ti"` — the machine the
project was developed on. Training falls back to CPU if CUDA is unavailable; note the *runtime*
requirements install CPU-only torch, so use `requirements-dev.txt` for GPU training.

### MLflow (optional)

`configs/default.yaml` points at `http://localhost:5000`. Start a server with `mlflow ui` before
training, or ignore it — training does not require a reachable tracking server. Experiment names are
declared per model (`fraud-detection/isolation-forest`, `fraud-detection/lstm-ae`).

## Dashboard

```bash
make dashboard
# or
streamlit run src/dashboard/app.py
```

Opens on http://localhost:8501 and redirects immediately to *Vue d'ensemble*. It reads from
`checkpoints/` and `data/demo/kaggle_demo.parquet`, so it works offline. See
[dashboard.md](dashboard.md).

## Notebooks

```bash
make notebook           # jupyter in notebooks/
make eda-all            # execute every notebook headlessly via nbconvert
```

Run them in numeric order: `06` (preprocessing) → `07`/`08`/`09` (training) → `11`/`12`/`13`/`14`
(evaluation) → `16`/`17` (SHAP). `02_three_models_demo.ipynb` is a standalone tour of all three
models.

## Development tooling

```bash
make format    # black + ruff --fix
make lint      # ruff + mypy
make test      # pytest with coverage
make clean     # remove caches
```

Configured in `pyproject.toml`: black and ruff at line length 100 targeting py311; ruff rule sets
E, F, I, N, W, UP, B, SIM, COM; mypy non-strict with `warn_return_any`; pytest with
`--cov=src --cov-report=term-missing --cov-report=html`.

> `pyproject.toml` sets `testpaths = ["tests"]` and coverage `fail_under = 0`, but **no `tests/`
> directory exists in the repository**. `make test` currently collects nothing. The tooling is
> configured and ready; the test suite has not been written.

## Verifying the install

```bash
python -c "import torch, sklearn, shap, streamlit; print('ok')"
ls checkpoints/*/            # model + scaler per model
make dashboard               # should load without downloading anything
```

## Troubleshooting

**`make` fails immediately on Linux/macOS** — the `PYTHON` path is Windows-specific. See the
platform note above.

**Kaggle download fails with 401/403** — missing or unreadable `~/.kaggle/kaggle.json`, or the
dataset's terms have not been accepted on the Kaggle website.

**CUDA out of memory** — lower `batch_size` in the model config (VAE 256, LSTM-AE 128), or set
`device.use_cuda: false`.

**Dashboard shows no data** — confirm `data/demo/kaggle_demo.parquet` exists and `checkpoints/`
contains both a model file and its `scaler.pkl`.

**Scores look wrong after loading a model** — the scaler and model must come from the same
checkpoint directory. A mismatched pair produces plausible-looking but meaningless scores.

**`clean` target fails on Windows** — it uses `find` and `rm -rf`; run it under Git Bash or WSL.
