# Architecture

## Pipeline

```mermaid
flowchart TB
    subgraph ACQ["1. Acquisition"]
        D1["download_kaggle_ccf.py"]
        D2["download_paysim.py"]
        D3["download_ieee.py"]
        D0["download_all.py"]
        LD["loader.py"]
    end

    subgraph PREP["2. Preprocessing"]
        FE["engineer_features()"]
        SC["FeatureScaler<br/>fit on NORMAL only"]
        SP["temporal_split /<br/>split_for_iforest / split_for_vae"]
        SB["sequence_builder.py<br/>sliding windows"]
    end

    subgraph TRAIN["3. Training"]
        T1["train_iforest.py"]
        T2["train_vae.py"]
        T3["train_lstm_ae.py"]
    end

    subgraph EVAL["4. Evaluation"]
        M["metrics.py"]
        T["threshold.py"]
        C["comparison.py"]
    end

    subgraph EXPL["5. Explainability"]
        S1["shap_iforest.py"]
        S2["shap_vae.py"]
    end

    subgraph SERVE["6. Serving"]
        CK["checkpoints/"]
        RP["reports/tables/"]
        DS["Streamlit dashboard"]
    end

    D1 --> LD
    D2 --> LD
    D3 --> LD
    D0 --> LD
    LD --> FE --> SC --> SP
    SP --> SB
    SP --> T1
    SP --> T2
    SB --> T3
    T1 --> CK
    T2 --> CK
    T3 --> CK
    CK --> M --> T --> C --> RP
    CK --> S1
    CK --> S2
    RP --> DS
    CK --> DS
    S1 --> DS
    S2 --> DS
```

## Module responsibilities

### `src/data/`

| Module | Role |
|---|---|
| `download_kaggle_ccf.py` | Kaggle Credit Card Fraud dataset |
| `download_paysim.py` | PaySim simulated mobile-money transactions |
| `download_ieee.py` | IEEE-CIS fraud dataset |
| `download_all.py` | Runs all downloaders |
| `loader.py` | Uniform load interface across datasets |
| `preprocessing.py` | Feature engineering, scaling, splitting |
| `sequence_builder.py` | Turns transactions into `(B, T, D)` windows for the LSTM |

`preprocessing.py` is the most consequential module in the project:

| Function / class | Role |
|---|---|
| `engineer_features(df, dataset_name)` | Per-dataset feature engineering |
| `FeatureScaler` | Fit/transform/persist scaling |
| `fit_scaler_on_normal_only(...)` | **Fits scaling on legitimate rows only** — the anti-leakage guarantee |
| `PreprocessingConfig` | Dataclass bundling the options |
| `apply_preprocessing(...)` | End-to-end orchestration |
| `temporal_split(...)` | Time-respecting split |
| `split_for_iforest(...)` / `split_for_vae(...)` | Model-specific split shapes |

Each model has its own split helper because the training regimes differ: Isolation Forest can take
a mixed set while the VAE must be shown only normal rows.

### `src/models/`

Three detectors behind one ABC — see [models.md](models.md). The invariant that makes everything
downstream simple: **`score()` always returns higher = more anomalous**, regardless of the
underlying library's convention.

### `src/training/`

One script per model (`train_iforest.py`, `train_vae.py`, `train_lstm_ae.py`), each merging
`configs/default.yaml` with its model-specific YAML, training, and writing to
`checkpoints/<model>/`: the model file, its `scaler.pkl`, and `history.json` for the deep models.

Persisting the scaler *next to* the model is deliberate — a model loaded with the wrong scaler
produces plausible but meaningless scores.

### `src/evaluation/`

`metrics.py` (metrics and plots), `threshold.py` (three selection strategies plus `CostMatrix`),
`comparison.py` (cross-model tables). Detail in [evaluation.md](evaluation.md).

### `src/explainability/`

`shap_utils.py` for shared plumbing, `shap_iforest.py` and `shap_vae.py` for model-specific
explainers. Tree models and reconstruction-based models need different SHAP explainers, which is
why these are separate.

### `src/dashboard/`

Streamlit multi-page app — see [dashboard.md](dashboard.md).

### `src/utils/`

`io.py` (path and file helpers), `setup.py` (seeding, device selection, logging).

## Configuration model

`configs/default.yaml` holds everything shared — seed, paths, dataset selection, split sizes,
device, MLflow URI. Each model config (`vae.yaml`, `iforest.yaml`, `lstm_ae.yaml`) overrides only
its `model`, `training` and `scoring` sections. Training scripts merge the two at load time; there
is no automatic YAML inheritance mechanism, the merge is explicit in code.

Full key reference: [configuration.md](configuration.md).

## Data flow invariants

Three rules the pipeline depends on. Breaking any of them silently corrupts results rather than
raising an error:

1. **Fit on normal only.** Both the scaler and the deep models see legitimate transactions
   exclusively during training.
2. **Score direction is fixed.** Higher = more anomalous, everywhere.
3. **Scaler travels with its model.** Every checkpoint directory contains the `scaler.pkl` that was
   fitted alongside it.

## Artefacts

```
checkpoints/
  iforest/      model.joblib, scaler.pkl
  vae/          model.pth, scaler.pkl, history.json
  lstm_ae/      model.pth, scaler.pkl, history.json
  lstm_ae_v2/   model.pth, scaler.pkl, history.json
reports/tables/
  final_comparison.csv      cross-model summary
  thresholds_final.json     chosen operating points + confusion counts
  roc_pr_curves.json        full curve data
data/demo/
  kaggle_demo.parquet       offline sample for the dashboard
```
