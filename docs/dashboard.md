# Dashboard

A Streamlit multi-page application for analyst triage: browse alerts, inspect a single transaction
with SHAP attribution, tune the decision threshold interactively, and compare models.

```bash
make dashboard
# or
streamlit run src/dashboard/app.py
```

Runs on http://localhost:8501. Reads only committed artefacts (`checkpoints/`,
`data/demo/kaggle_demo.parquet`, `reports/tables/`), so it works with no dataset downloads and no
training.

The UI is in French.

## Structure

```
src/dashboard/
  app.py                              entry point - config, then st.switch_page
  pages/
    1_🏠_Vue_d_ensemble.py            overview + KPIs
    2_📊_Alertes_en_direct.py         live alert feed
    3_🧾_Détail_transaction.py        per-transaction detail + SHAP
    4_🎚️_Réglage_du_seuil.py         interactive threshold tuning
    5_📈_Comparaison_des_modèles.py   model comparison
  utils/
    model_loader.py                   cached artefact loading
    scoring.py                        score one transaction with each model
    shap_display.py                   SHAP waterfall -> matplotlib figure
    sidebar.py                        shared sidebar + model status
  components/
```

`app.py` does nothing but configure the page and `st.switch_page()` to *Vue d'ensemble* — all logic
lives in the pages. Streamlit derives navigation order and labels from the filename prefixes.

## Artefact loading

`utils/model_loader.py` centralises every disk read, with Streamlit caching applied by artefact
type:

| Decorator | Used for |
|---|---|
| `@st.cache_resource` | Live Python objects — models, scalers |
| `@st.cache_data` | Serialisable data — DataFrames, JSON dicts |

Each `load_*` function is cached so the disk is read once per session rather than on every rerun,
and a missing artefact is treated as an **expected** state — an untrained checkpoint or an
ungenerated demo sample surfaces as a UI message rather than a raw stacktrace in the browser.

`check_all_loaded()` drives the ✓/✗ status indicators in the sidebar. It performs a real load rather
than a file-existence check, cached for 5 seconds so frequent reruns stay cheap.

## Threshold page — read this before interpreting the slider

Page 4 recomputes precision, recall, F1 and cost live, delegating to `src/evaluation/metrics.py` and
`src/evaluation/threshold.py` rather than reimplementing anything.

The slider is fixed to `[0.0, 1.0]` for both models for interface consistency, but **the two models
do not share a score scale**:

- **Isolation Forest** is normalised to [0, 1] by construction (`IsolationForestModel.score`), so
  the slider position *is* the threshold.
- **VAE** produces an unbounded reconstruction MSE (tens to hundreds — the committed operating point
  is 155.8). Here the slider position is a **relative** position between the minimum and maximum
  scores observed on the demo set. The actual threshold in the model's native scale is displayed
  next to the slider.

Comparing raw slider positions between the two models is meaningless; compare the resulting
precision/recall/cost instead.

## Known limitation — LSTM-AE is not scored on this page

`utils/scoring.py` documents this explicitly. The LSTM-AE was trained on **PaySim sequences** of 5
consecutive transactions per destination account (`nameDest`), using 6 PaySim-specific behavioural
features (log-transformed amount, balance deltas, amount ratio, cyclic encoding of `step`).

The demo dataset is **isolated Kaggle CCF transactions** with PCA-anonymised features. There is no
account grouping, no time ordering, and no feature overlap — so the LSTM-AE cannot be applied to it,
and pages that score individual transactions cover Isolation Forest and VAE only.

> `scoring.py` references `scripts/build_paysim_v2.py` for the PaySim feature construction. That
> script is not present in the repository — the `lstm_ae_v2` checkpoint exists without its
> generating script.

## Demo data

`data/demo/kaggle_demo.parquet` — 1,552 rows: all 52 frauds from the Kaggle CCF test split plus
1,500 randomly sampled normal transactions (`random_state=42`), giving a fraud rate of ~3.35%.

That rate is **deliberately ~28× higher than reality** (0.12%) so the demo shows something
interesting. It is not statistically representative, and metrics computed on it will look better
than the true test-set metrics in [evaluation.md](evaluation.md). `data/demo/README.md` flags the
sample as provisional.

## Theme

`.streamlit/config.toml` — dark base, gold accent, red reserved for alerts:

| Key | Value |
|---|---|
| `base` | `dark` |
| `primaryColor` | `#D4AF37` (gold — buttons, active widgets) |
| `backgroundColor` | `#0F1117` |
| `secondaryBackgroundColor` | `#1C1F26` (sidebar, cards) |
| `textColor` | `#EAEAEA` |

Streamlit resolves `.streamlit/config.toml` relative to the **working directory** at launch, not the
script's directory. `make dashboard` runs from the project root, so the root copy applies. An
identical copy exists at `src/dashboard/.streamlit/config.toml` for launches from that directory.
Keep the two in sync if you change the theme.

## SHAP rendering

`shap.plots.waterfall` draws onto the current matplotlib figure and returns nothing useful.
`utils/shap_display.py` wraps it to capture and return the figure, so callers pass an explicit
`fig` to `st.pyplot(fig)` instead of relying on implicit global matplotlib state — which breaks
under Streamlit's rerun model.

## Deployment

`requirements.txt` is built for free hosting: CPU-only torch from the PyTorch CPU index, minimal
dependency set, no MLflow or Kaggle.

For Streamlit Community Cloud or Hugging Face Spaces, point the entry at `src/dashboard/app.py`.
Committed checkpoints and the demo parquet mean no runtime downloads are required.
