# Fraud Detection by Anomaly Detection — VAE, LSTM-Autoencoder, Isolation Forest

Bank-fraud detection treated as an **unsupervised anomaly detection** problem. Three models are
trained on legitimate transactions only, then score unseen transactions by how badly they fail to
be reconstructed or how easily they are isolated. Includes SHAP explainability, cost-based
threshold selection, and a Streamlit dashboard for analyst triage.

Final-year project (PFE). Code and configuration are in French in places; this documentation is in
English.

---

## Contents

- [Approach](#approach)
- [Results](#results)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Project structure](#project-structure)
- [Documentation](#documentation)

---

## Approach

Fraud is rare — 0.12% of the Kaggle credit-card dataset. Training a supervised classifier on that
imbalance is possible but fragile, and it cannot recognise a fraud pattern it has never been
labelled on. This project takes the other route:

1. **Learn what normal looks like.** Fit each model on non-fraudulent transactions only.
2. **Score by surprise.** Reconstruction error (VAE, LSTM-AE) or isolation depth (Isolation Forest)
   becomes the anomaly score — high score, more anomalous.
3. **Choose a threshold economically.** Not by F1, but by minimising the expected cost of a
   decision, where a missed fraud costs far more than a false alarm.

| Model | Family | Captures |
|---|---|---|
| **Isolation Forest** | Tree ensemble | Point anomalies, no training on GPU needed |
| **VAE** | Probabilistic deep | Non-linear structure of normal transactions |
| **LSTM-Autoencoder** | Sequential deep | Anomalous *sequences* of behaviour over time |

## Results

From [`reports/tables/final_comparison.csv`](reports/tables/final_comparison.csv) and
[`reports/tables/thresholds_final.json`](reports/tables/thresholds_final.json). Thresholds are
cost-optimal with `cost_FN = 122`, `cost_FP = 10`.

| Model | Dataset | AUC-ROC | AUC-PR | Precision | Recall | F1 | Total cost |
|---|---|---|---|---|---|---|---|
| **VAE** | Kaggle CCF test | 0.9077 | **0.1139** | 0.1917 | **0.4423** | **0.2674** | **4,508** |
| Isolation Forest | Kaggle CCF test | **0.9091** | 0.0497 | 0.0952 | 0.2692 | 0.1407 | 5,966 |
| LSTM-AE | PaySim test | 0.8539 | 0.0527 | 0.0900 | 0.2065 | 0.1253 | 143,460,470 |

Confusion at the chosen thresholds (Kaggle CCF test: 42,722 transactions, 52 frauds):

| Model | TP | FP | FN | TN |
|---|---|---|---|---|
| VAE | 23 | 97 | 29 | 42,573 |
| Isolation Forest | 14 | 133 | 38 | 42,537 |

### Reading these numbers honestly

**The VAE wins**, and it wins on the metrics that matter here: AUC-PR (0.114 vs 0.050 — more than
double), recall (0.44 vs 0.27), and total cost (4,508 vs 5,966). Isolation Forest's marginally
better AUC-ROC (0.9091 vs 0.9077) is the least informative of the three: **ROC-AUC is misleading at
a 0.12% positive rate**, because the false-positive rate is diluted by 42,000 negatives. AUC-PR is
the honest summary statistic, and there the gap is decisive.

That said, absolute performance is modest — the best model catches **23 of 52 frauds** and raises 97
false alarms doing it. This is the expected shape of a purely unsupervised result on this dataset,
not a bug. A precision of 0.19 means roughly 1 in 5 flagged transactions is genuinely fraudulent,
which is workable for an analyst review queue but would be unacceptable as an automatic block.

The LSTM-AE's cost figure (143M) is **not comparable** to the other two — it is evaluated on PaySim,
where transaction amounts are orders of magnitude larger, so the cost matrix produces a different
scale entirely. Compare it on AUC-PR (0.0527) instead.

## Architecture

```mermaid
flowchart LR
    subgraph DATA["Data"]
        DL["src/data/download_*.py<br/>Kaggle CCF / PaySim / IEEE-CIS"]
        PP["src/data/preprocessing.py<br/>engineer_features, FeatureScaler"]
        SEQ["src/data/sequence_builder.py<br/>sliding windows for LSTM"]
    end

    subgraph MODELS["Models - fit on normal traffic only"]
        IF["IsolationForestModel"]
        VAE["VAE<br/>encoder mu/logvar + decoder"]
        LSTM["LSTMAutoencoder<br/>encoder-bottleneck-decoder"]
    end

    subgraph EVAL["Evaluation"]
        MET["metrics.py<br/>AUC-ROC, AUC-PR, P@k, R@k"]
        THR["threshold.py<br/>F1 / Youden / cost-optimal"]
        CMP["comparison.py"]
    end

    subgraph OUT["Output"]
        SHAP["explainability/<br/>SHAP for IF and VAE"]
        DASH["dashboard/<br/>Streamlit, 5 pages"]
        REP["reports/tables/"]
    end

    DL --> PP
    PP --> SEQ
    PP --> IF
    PP --> VAE
    SEQ --> LSTM
    IF --> MET
    VAE --> MET
    LSTM --> MET
    MET --> THR --> CMP --> REP
    IF --> SHAP
    VAE --> SHAP
    SHAP --> DASH
    THR --> DASH
```

A critical detail: **the scaler is fitted on normal transactions only**
(`fit_scaler_on_normal_only`). Fitting it on the full set would leak information about fraudulent
transactions into the preprocessing step and inflate every result downstream.

All three models implement the same `AnomalyDetector` interface (`src/models/base.py`) —
`fit`, `score`, `predict`, `save`, `load` — so evaluation and the dashboard treat them
interchangeably.

## Quickstart

Requires Python 3.11+.

```bash
make setup           # create .venv
make install         # runtime dependencies (CPU-only torch)
make install-dev     # + training, MLflow, Kaggle, notebooks

make data-kaggle     # download Kaggle Credit Card Fraud
make data-paysim     # download PaySim
make data-all        # everything

make dashboard       # streamlit run src/dashboard/app.py
```

Training a model directly:

```bash
python -m src.training.train_iforest
python -m src.training.train_vae
python -m src.training.train_lstm_ae
```

Pre-trained checkpoints are committed under `checkpoints/`, so the dashboard runs without training
anything.

Development:

```bash
make format          # black + ruff --fix
make lint            # ruff + mypy
make test            # pytest with coverage
```

> The Makefile hardcodes `.venv/Scripts/python.exe` — a **Windows** virtualenv layout. On Linux or
> macOS change `PYTHON` to `$(VENV)/bin/python`.

## Datasets

| Dataset | Used by | Notes |
|---|---|---|
| **Kaggle Credit Card Fraud** | Isolation Forest, VAE | 30 features (PCA-anonymised V1–V28 + Time + Amount), fraud rate 0.17% |
| **PaySim** | LSTM-Autoencoder | Simulated mobile-money transactions, has the user/time structure sequences need |
| **IEEE-CIS** | downloader present | `src/data/download_ieee.py` exists; no trained checkpoint committed |

Splits: 20% test, 10% validation, seed 42. `temporal_split` is available for time-respecting splits.

`data/demo/kaggle_demo.parquet` powers the dashboard offline: all 52 test-set frauds plus 1,500
random normal transactions (1,552 rows, ~3.35% fraud). It is **deliberately over-enriched** for
demonstration and is not statistically representative — see
[`data/demo/README.md`](data/demo/README.md).

## Project structure

```
src/
  data/            downloaders, loader, preprocessing, sequence_builder
  models/          base (ABC), isolation_forest, vae, lstm_ae
  training/        train_iforest, train_vae, train_lstm_ae
  evaluation/      metrics, threshold, comparison
  explainability/  shap_utils, shap_iforest, shap_vae
  dashboard/       Streamlit app - 5 pages + model_loader, scoring, shap_display
  utils/           io, setup
configs/           default.yaml + per-model overrides
checkpoints/       trained models, scalers, training history
reports/tables/    final_comparison.csv, thresholds_final.json, roc_pr_curves.json
notebooks/         11 notebooks: preprocessing, training, evaluation, SHAP
data/demo/         offline demo sample for the dashboard
```

### Dashboard pages

| Page | Purpose |
|---|---|
| 1 — Vue d'ensemble | Overview and KPIs |
| 2 — Alertes en direct | Live alert feed |
| 3 — Détail transaction | Per-transaction detail with SHAP attribution |
| 4 — Réglage du seuil | Interactive threshold tuning against the cost matrix |
| 5 — Comparaison des modèles | Side-by-side model comparison |

### Notebooks

`02_three_models_demo`, `06_preprocessing_pipeline`, `07_train_isolation_forest`, `08_train_vae`,
`09_train_lstm_ae`, `11_evaluation_metrics`, `12_threshold_analysis`,
`13_model_comparison_kaggle`, `14_lstm_ae_evaluation_paysim`, `16_shap_isolation_forest`,
`17_shap_vae`.

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Pipeline, module responsibilities, interfaces |
| [docs/setup.md](docs/setup.md) | Install, datasets, training, running the dashboard |
| [docs/models.md](docs/models.md) | Each model's theory, architecture and scoring convention |
| [docs/configuration.md](docs/configuration.md) | Every key in `configs/*.yaml` |
| [docs/evaluation.md](docs/evaluation.md) | Metrics, threshold strategies, cost matrix |
| [docs/dashboard.md](docs/dashboard.md) | Streamlit app structure and deployment |
| [docs/development.md](docs/development.md) | Conventions, tooling, extending the project |

## License

MIT (declared in `pyproject.toml`).
