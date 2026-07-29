# Development

## Tooling

```bash
make format    # black + ruff --fix on src and tests
make lint      # ruff check + mypy on src
make test      # pytest with coverage
make clean     # remove __pycache__, .pytest_cache, .mypy_cache, .ruff_cache, htmlcov, .coverage
```

All configured in `pyproject.toml` — see [configuration.md](configuration.md#tooling-configuration-pyprojecttoml).

> `make clean` uses `find` and `rm -rf`; on Windows run it under Git Bash or WSL.

## Conventions

Established consistently across the codebase and worth matching:

- **`from __future__ import annotations`** at the top of every module.
- **Full type hints**, including `Self` on `fit`/`load` returns (requires Python 3.11).
- **Google-style docstrings** with `Args:`, `Returns:`, `Raises:` and `Example:` blocks containing
  runnable doctest-style snippets.
- **Section dividers** — `# ---------------------------------------------------------------------------`
  between logical blocks in long modules.
- **Mathematical formulas written out in docstrings** with the paper they come from cited by author
  and year. `vae_loss` and `find_optimal_threshold_cost` are good models to imitate.
- **Private helpers prefixed `_`** (`_clean`, `_confusion_at`, `_check_has_positives`).
- **Line length 100** (black + ruff).

Docstrings and comments are predominantly **French**; identifiers, type hints and public API names
are English. New code should follow the same split rather than mixing within a docstring.

## The three invariants

Break any of these and results become wrong rather than throwing:

**1. `score()` returns higher = more anomalous.** Always, for every model, regardless of the
underlying library. `IsolationForestModel.score` exists mainly to invert and normalise sklearn's
opposite convention. Any new detector must respect this or every evaluation function will silently
rank backwards.

**2. Fit on normal data only.** Models and the scaler (`fit_scaler_on_normal_only`) see legitimate
transactions exclusively during training. Fitting the scaler on the full set leaks fraud
information into preprocessing.

**3. The scaler travels with its model.** Every `checkpoints/<model>/` contains the `scaler.pkl`
fitted alongside it. Loading a model with a different scaler produces plausible but meaningless
scores — there is no error to catch this.

## Adding a model

1. Subclass `AnomalyDetector` (or `DeepAnomalyDetector` for PyTorch) in `src/models/`.
2. Implement `name`, `fit`, `score`, `save`, `load`. Do not override `predict` — the base class
   derives it from `score`.
3. Add `configs/<model>.yaml` with `model`, `training` and `scoring` sections.
4. Add `src/training/train_<model>.py` merging `default.yaml` with your config, and saving the model
   **and its scaler** to `checkpoints/<model>/`.
5. Register in `src/dashboard/utils/model_loader.py` if it should appear in the dashboard.
6. Add it to the comparison in `src/evaluation/comparison.py`.

The abstract interface means evaluation, threshold selection and the dashboard need no changes
beyond registration.

## Adding a dataset

1. Write `src/data/download_<name>.py` and add a `make data-<name>` target.
2. Extend `engineer_features(df, dataset_name)` in `src/data/preprocessing.py` with a branch for it.
3. Add a loading branch in `src/data/loader.py`.
4. Set `dataset.name` and `dataset.target_column` in `configs/default.yaml` — labels differ (`Class`
   for Kaggle CCF, `isFraud` for PaySim).

## Adding a dashboard page

Create `src/dashboard/pages/N_emoji_Name.py`. Streamlit derives navigation order and labels from the
filename, so the numeric prefix is the ordering mechanism.

Load artefacts through `utils/model_loader.py` (never read from disk directly — it owns the caching)
and compute metrics through `src/evaluation/`, never reimplemented locally. Page 4 is the reference
for doing this correctly.

## Notebooks

Numbered by pipeline stage: `06` preprocessing → `07`/`08`/`09` training → `11`/`12`/`13`/`14`
evaluation → `16`/`17` SHAP. `02_three_models_demo.ipynb` is a standalone tour.

`make eda-all` executes them headlessly via `nbconvert`. Notebooks are excluded from mypy.

Note the gaps in numbering (no 01, 03–05, 10, 15) — intermediate notebooks were removed or never
committed.

## Testing

`pyproject.toml` is fully configured for pytest with coverage, but **`tests/` does not exist**.
`make test` currently collects nothing.

If you add tests, the configuration expects them in `tests/`, `src/dashboard/*` is excluded from
coverage (Streamlit is not pytest-testable), and `S101` (bare assert) is already permitted under
`tests/**`. Raise `fail_under` from 0 as coverage accumulates, as the inline comment suggests.

The highest-value targets are the invariants above: score direction per model, scaler-fitted-on-
normal-only, and the threshold sweep's confusion arithmetic.

## Known gaps

- **No `tests/` directory** despite full pytest configuration.
- **`scripts/` is referenced but absent.** `src/dashboard/utils/scoring.py` cites
  `scripts/build_paysim_v2.py` for the PaySim v2 feature construction; the `lstm_ae_v2` checkpoint
  exists without its generating script, so that model is not reproducible from this repository.
- **Theory docs referenced but missing.** Model docstrings point to `docs/02_models/01_vae_theory.md`,
  `02_iforest_theory.md`, `03_lstm_ae_theory.md`. The theory is consolidated in
  [models.md](models.md) instead.
- **`configs/lstm_ae.yaml` describes v1** (`length: 10`), not the committed v2 checkpoint
  (5-transaction PaySim windows).
- **Makefile is Windows-only** — `PYTHON := $(VENV)/Scripts/python.exe`.
- **IEEE-CIS downloader exists but no model was trained on it.**
- **`data/demo/kaggle_demo.parquet` is marked provisional** by its own README, pending a curated
  replacement.
