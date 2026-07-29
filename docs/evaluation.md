# Evaluation and thresholds

## Why accuracy is useless here

The Kaggle test split holds 42,722 transactions of which **52 are fraudulent** (0.12%). Predicting
"legitimate" for everything scores 99.88% accuracy and catches nothing. Every metric on this page
is chosen to be informative under that imbalance.

## Metrics

`src/evaluation/metrics.py`.

| Function | Use |
|---|---|
| `compute_auc_roc` / `roc_auc` | Ranking quality, insensitive to threshold |
| `compute_auc_pr` / `pr_auc` | **Primary metric** — sensitive to the positive class |
| `precision_at_threshold`, `recall_at_threshold`, `f1_at_threshold` | Operating-point metrics |
| `precision_at_k`, `recall_at_k` | Analyst-queue framing: "of the top k flagged, how many are fraud?" |
| `optimal_threshold` | Threshold search |
| `confusion_matrix_at_threshold` | TP/FP/FN/TN at an operating point |
| `full_evaluation_report` | Everything for one model |
| `compute_full_metrics_table` | Multi-model comparison table |
| `benchmark_inference_latency` | Inference cost |
| `plot_roc_curve`, `plot_pr_curve`, `plot_score_distribution` | Figures |

Guards `_check_has_positives` and `_check_two_classes` short-circuit metrics that are undefined
when a split contains a single class — a real hazard when subsampling this data.

### ROC-AUC vs PR-AUC

This project's own results demonstrate why the distinction matters:

| Model | AUC-ROC | AUC-PR |
|---|---|---|
| Isolation Forest | **0.9091** | 0.0497 |
| VAE | 0.9077 | **0.1139** |

By ROC-AUC the two models look equivalent, with Isolation Forest marginally ahead. By PR-AUC the
VAE is **2.3× better**. ROC-AUC's false-positive rate has 42,670 negatives in its denominator, so
even 133 false alarms barely move it. PR-AUC's precision has only the flagged set in its
denominator and reflects what an analyst actually experiences.

**Rank models by AUC-PR in this repository.** ROC-AUC is reported for comparability with published
work, not for model selection.

`precision_at_k` and `recall_at_k` are the most operationally honest metrics available here: they
answer "if the team can review 100 alerts a day, how much fraud do we catch?"

## Threshold selection

`src/evaluation/threshold.py`. Three strategies:

| Function | Optimises |
|---|---|
| `find_optimal_threshold_f1` | F1 — balances precision and recall symmetrically |
| `find_optimal_threshold_youden` | Youden's J = sensitivity + specificity − 1 |
| `find_optimal_threshold_cost` | **Total operational cost** — the one used for the final results |

`threshold_sweep` evaluates a grid (default 200 points) producing per-threshold precision, recall,
F1 and confusion counts. `summarize_thresholds` compares the strategies side by side.

### Cost-optimal thresholds

```
C(tau) = cost_fn * FN(tau) + cost_fp * FP(tau)
```

The `CostMatrix` dataclass encodes the asymmetry. In fraud detection `cost_fn >> cost_fp`: a missed
fraud costs the transaction value plus remediation, a false alarm costs a few minutes of review. So
this method deliberately selects a **lower** threshold than F1 optimisation would, catching more
fraud and accepting more false alarms.

The committed results use `cost_fn = 122`, `cost_fp = 10` — a ratio of about 12:1.

`_clean` excludes NaN scores before any sweep; `find_optimal_threshold_cost` rejects negative
costs with a `ValueError`.

## Final results

[`reports/tables/thresholds_final.json`](../reports/tables/thresholds_final.json) — Kaggle CCF test,
42,722 samples, 52 frauds:

### VAE

| | |
|---|---|
| Method | cost_optimal |
| Threshold | 155.795826 |
| Precision / Recall / F1 | 0.1917 / 0.4423 / 0.2674 |
| TP / FP / FN / TN | 23 / 97 / 29 / 42,573 |
| Total cost | **4,508** |
| Youden's J | 0.4400 |

### Isolation Forest

| | |
|---|---|
| Method | cost_optimal |
| Threshold | 0.695609 |
| Precision / Recall / F1 | 0.0952 / 0.2692 / 0.1407 |
| TP / FP / FN / TN | 14 / 133 / 38 / 42,537 |
| Total cost | **5,966** |
| Youden's J | 0.2661 |

The VAE catches 9 more frauds while raising 36 *fewer* false alarms — better on both axes
simultaneously, which is why the cost gap (4,508 vs 5,966) is unambiguous.

### Cross-model summary

[`reports/tables/final_comparison.csv`](../reports/tables/final_comparison.csv):

| Model | Dataset | n | frauds | rate | AUC-ROC | AUC-PR | F1 | Cost |
|---|---|---|---|---|---|---|---|---|
| Isolation Forest | Kaggle CCF | 42,722 | 52 | 0.00122 | 0.9091 | 0.0497 | 0.1407 | 5,966 |
| VAE | Kaggle CCF | 42,722 | 52 | 0.00122 | 0.9077 | 0.1139 | 0.2674 | 4,508 |
| LSTM-AE | PaySim | 115,834 | 460 | 0.00397 | 0.8539 | 0.0527 | 0.1253 | 143,460,470 |

> The LSTM-AE row is evaluated on a **different dataset**. Its cost (143M) reflects PaySim's much
> larger transaction amounts and is not comparable to the Kaggle rows. Compare it on AUC-PR
> (0.0527) — roughly Isolation Forest's level, and half the VAE's.

`reports/tables/roc_pr_curves.json` holds the full curve data behind these summary points.

## Preventing leakage

Two safeguards, both easy to get wrong and both fatal to the validity of the numbers above:

1. **`fit_scaler_on_normal_only`** — the scaler is fitted on legitimate transactions only. Fitting on
   the full set would encode information about fraud into the normalisation and inflate every
   downstream result.
2. **`temporal_split`** — available for time-respecting splits, avoiding the leakage of a random
   split when transactions are ordered in time.

Split defaults: 20% test, 10% validation, seed 42.

## Explainability

`src/explainability/` — `shap_utils.py` plus model-specific `shap_iforest.py` and `shap_vae.py`.
SHAP attributes an anomaly score back to individual features, which is what makes an alert
actionable rather than a bare number. Surfaced in dashboard page 3 (*Détail transaction*) via
`src/dashboard/utils/shap_display.py`.

Notebooks: `16_shap_isolation_forest.ipynb`, `17_shap_vae.ipynb`.

## Reproducing

```bash
python -m src.training.train_iforest
python -m src.training.train_vae
python -m src.training.train_lstm_ae
```

Then `11_evaluation_metrics.ipynb`, `12_threshold_analysis.ipynb`,
`13_model_comparison_kaggle.ipynb` and `14_lstm_ae_evaluation_paysim.ipynb` regenerate the tables in
`reports/tables/`. Seed is 42 throughout (`configs/default.yaml`).
