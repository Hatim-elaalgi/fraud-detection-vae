# Configuration

Configuration lives in `configs/`. `default.yaml` holds shared settings; each model file overrides
only its `model`, `training` and `scoring` sections. Training scripts merge the two explicitly at
load time — there is no automatic YAML inheritance.

## `configs/default.yaml`

### Seed

| Key | Value |
|---|---|
| `seed` | 42 |

Used for splits, model random states, and the demo sample.

### Paths

| Key | Value |
|---|---|
| `paths.data_raw` | `data/raw` |
| `paths.data_processed` | `data/processed` |
| `paths.data_sequences` | `data/sequences` |
| `paths.checkpoints` | `checkpoints` |
| `paths.reports` | `reports` |

### Dataset

| Key | Value | Notes |
|---|---|---|
| `dataset.name` | `ccf` | `ccf` \| `paysim` \| `ieee-cis` |
| `dataset.target_column` | `Class` | Kaggle CCF label column |
| `dataset.test_size` | 0.2 | |
| `dataset.val_size` | 0.1 | |
| `dataset.fraud_rate` | 0.0017 | Kaggle CCF prevalence, used to parameterise `contamination` |

Switching `dataset.name` also requires a matching `target_column` — PaySim uses `isFraud`, not
`Class`.

### Device

| Key | Value |
|---|---|
| `device.use_cuda` | true |
| `device.gpu_name` | `"GTX 1650 Ti"` |

`gpu_name` is documentation of the development machine, not a selector. Training falls back to CPU
when CUDA is unavailable — but note that `requirements.txt` installs **CPU-only** torch, so GPU
training needs `requirements-dev.txt`.

### Logging

| Key | Value |
|---|---|
| `logging.mlflow_tracking_uri` | `http://localhost:5000` |
| `logging.log_level` | `INFO` |

MLflow is optional; training does not require a reachable tracking server.

---

## `configs/iforest.yaml`

### Model

| Key | Value | Meaning |
|---|---|---|
| `n_estimators` | 100 | Trees in the ensemble |
| `max_samples` | 256 | ψ — subsample size per tree (Liu et al. 2012) |
| `contamination` | `auto` | Expected anomaly proportion |
| `max_features` | 1.0 | Features considered per split |
| `random_state` | 42 | |

### Scoring / training

| Key | Value |
|---|---|
| `scoring.threshold` | 0.6 |
| `training.output_filename` | `model.joblib` |
| `mlflow.experiment_name` | `fraud-detection/isolation-forest` |

Tuning grid (`training.param_grid`): `n_estimators` [100, 200, 300], `max_samples` ["auto", 256,
512], `contamination` [0.001, 0.0017, 0.005].

> `scoring.threshold: 0.6` is a placeholder default. The threshold actually used in the results is
> **0.695609**, derived by cost optimisation and recorded in `reports/tables/thresholds_final.json`.
> See [evaluation.md](evaluation.md).

---

## `configs/vae.yaml`

### Model

| Key | Value | Meaning |
|---|---|---|
| `input_dim` | 30 | Adjusted automatically per dataset |
| `latent_dim` | 8 | Bottleneck size |
| `h1` | 64 | First hidden layer (encoder and decoder) |
| `h2` | 32 | Second hidden layer |
| `beta` | 1.0 | 1 = standard VAE; > 1 = β-VAE disentanglement |

### Training

| Key | Value | Meaning |
|---|---|---|
| `epochs` | 200 | |
| `batch_size` | 256 | |
| `learning_rate` | 0.001 | Adam |
| `weight_decay` | 1e-5 | L2 |
| `warmup_epochs` | 10 | KL annealing — β ramps from 0 |
| `early_stopping_patience` | 15 | |
| `grad_clip_norm` | 5.0 | |
| `optimizer` | adam | |

KL warm-up matters: without it the KL term dominates early training and collapses the latent space.
`checkpoints/vae/history.json` shows `beta: 0.0` at epoch 0, confirming the ramp is active.

### Scoring

| Key | Value | Meaning |
|---|---|---|
| `method` | `reconstruction_error` | or `reconstruction_probability` (An & Cho 2015) |
| `mc_samples` | 10 | Monte-Carlo draws, only for `reconstruction_probability` |
| `threshold_percentile` | 99 | Percentile-based fallback threshold |

---

## `configs/lstm_ae.yaml`

### Model

| Key | Value | Meaning |
|---|---|---|
| `input_size` | 32 | Feature dimension D |
| `hidden_size` | 64 | LSTM hidden state H |
| `latent_dim` | 16 | Bottleneck L |
| `num_layers` | 1 | |
| `dropout` | 0.0 | |
| `reverse_output` | true | Reversed reconstruction (Srivastava et al. 2015) |

### Sequence

| Key | Value | Meaning |
|---|---|---|
| `strategy` | `sliding_window` | or `per_user` |
| `length` | 10 | Window length T |
| `stride` | 1 | Window step |

> The committed `lstm_ae_v2` checkpoint was built from PaySim sequences of **5** transactions per
> `nameDest` with 6 engineered behavioural features, per `src/dashboard/utils/scoring.py`. That does
> not match `length: 10` here — the config reflects the v1 configuration. The generating script
> (`scripts/build_paysim_v2.py`) is referenced but not present in the repository.

### Training / scoring

| Key | Value |
|---|---|
| `epochs` | 300 |
| `batch_size` | 128 |
| `learning_rate` | 0.001 |
| `weight_decay` | 1e-5 |
| `optimizer` | adam |
| `grad_clip_norm` | 5.0 |
| `early_stopping_patience` | 20 |
| `scoring.granularity` | `sequence` (or `timestep`) |
| `scoring.threshold_percentile` | 99 |
| `mlflow.experiment_name` | `fraud-detection/lstm-ae` |

`granularity: timestep` scores each position in a window, useful for locating *where* an anomalous
sequence went wrong; `sequence` gives one score per window.

---

## Tooling configuration (`pyproject.toml`)

| Tool | Settings |
|---|---|
| black | line-length 100, target py311 |
| ruff | line-length 100, rules E/F/I/N/W/UP/B/SIM/COM; ignores E501 (black owns it), COM812 (conflicts with black); first-party `src` |
| mypy | py311, `strict = false`, `warn_return_any`, `ignore_missing_imports`, excludes `notebooks/` and `docs/` |
| pytest | `testpaths = ["tests"]`, `--cov=src --cov-report=term-missing --cov-report=html` |
| coverage | source `src`, omits `tests/*` and `src/dashboard/*` (Streamlit is not pytest-testable), `fail_under = 0` |

`fail_under = 0` is intentional — the comment in the file says to raise it as tests accumulate.
Note that no `tests/` directory exists yet.

## Streamlit theme

`.streamlit/config.toml` — see [dashboard.md](dashboard.md#theme). A duplicate lives at
`src/dashboard/.streamlit/config.toml`; keep both in sync.
