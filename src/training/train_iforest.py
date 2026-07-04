"""Entraînement Isolation Forest avec grid search hyperparamètres et suivi MLflow.

Usage::

    py -m src.training.train_iforest                          # config par défaut
    py -m src.training.train_iforest --config configs/iforest.yaml

Le script charge les données prétraitées (parquets Phase 02), itère sur la grille
de paramètres, évalue chaque combinaison sur le split de validation via l'AUC-PR,
logge tous les résultats dans MLflow (runs imbriqués) et sauvegarde le meilleur
modèle dans ``checkpoints/iforest/model.joblib``.

Convention de score
-------------------
``IsolationForestModel.anomaly_score`` retourne des valeurs dans [0, 1] où
1 = très anormal.  L'AUC-PR est calculée sur ces scores (labels ne servent
qu'à la *sélection* — l'entraînement reste entièrement non supervisé).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid

# ── Résolution racine du projet ──────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_ROOT = next(p for p in [_HERE, *_HERE.parents] if (p / "pyproject.toml").exists())
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models.isolation_forest import IsolationForestModel  # noqa: E402
from src.utils.setup import get_logger, set_seed               # noqa: E402

_logger = get_logger("training.iforest")

# ── Grille de paramètres de référence (surchargée par le YAML) ──────────────
PARAM_GRID: dict[str, list[Any]] = {
    "n_estimators": [100, 200, 300],
    "max_samples": ["auto", 256, 512],
    "contamination": [0.001, 0.0017, 0.005],
}

# Colonnes features CCF — identiques à CCF_FEATURE_COLS du notebook Phase 02.
# Les parquets contiennent ces colonnes pré-scalées (StandardScaler, normal-only).
_CCF_FEATURE_COLS: list[str] = (
    [f"V{i}" for i in range(1, 29)]
    + ["Amount_log", "Hour", "Hour_sin", "Hour_cos"]
)


# ---------------------------------------------------------------------------
# Utilitaires internes
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict) -> dict:
    """Fusionne deux dicts de configuration de manière récursive.

    Les valeurs de *override* prennent le dessus sur *base*.  Les sous-dicts
    sont fusionnés récursivement ; les scalaires et listes sont remplacés.

    Args:
        base: Dictionnaire de configuration de référence (default.yaml).
        override: Dictionnaire surchargeant *base* (iforest.yaml).

    Returns:
        Nouveau dictionnaire fusionné.

    Example:
        >>> _deep_merge({"a": 1, "b": {"x": 2}}, {"b": {"y": 3}})
        {'a': 1, 'b': {'x': 2, 'y': 3}}
    """
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _load_config(iforest_path: Path) -> dict:
    """Charge et fusionne default.yaml + iforest.yaml.

    Args:
        iforest_path: Chemin vers ``configs/iforest.yaml``.

    Returns:
        Dictionnaire de configuration fusionné.

    Raises:
        FileNotFoundError: Si l'un des fichiers est introuvable.
    """
    default_path = iforest_path.parent / "default.yaml"

    def _read(path: Path) -> dict:
        if not path.exists():
            raise FileNotFoundError(f"Config introuvable : {path}")
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    base = _read(default_path)
    override = _read(iforest_path)
    return _deep_merge(base, override)


def _load_split(
    processed_dir: Path,
    split: str,
    feature_cols: list[str],
    label_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Charge un split parquet et retourne (X, y).

    Args:
        processed_dir: Répertoire contenant les parquets.
        split: ``"train"``, ``"val"`` ou ``"test"``.
        feature_cols: Colonnes à utiliser comme features.
        label_col: Colonne binaire de label (0 = normal, 1 = fraude).

    Returns:
        Tuple ``(X, y)`` avec ``X`` de forme ``(n, n_features)`` et
        ``y`` de forme ``(n,)``.

    Raises:
        FileNotFoundError: Si le parquet n'existe pas.
        KeyError: Si des colonnes sont absentes du parquet.
    """
    path = processed_dir / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Parquet introuvable : {path}\n"
            "Exécutez d'abord notebooks/06_preprocessing_pipeline.ipynb."
        )
    df = pd.read_parquet(path)
    missing = [c for c in feature_cols + [label_col] if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes absentes de {path.name} : {missing}")
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[label_col].to_numpy(dtype=np.int32)
    return X, y


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------


def grid_search_iforest(
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    param_grid: dict[str, list[Any]],
    *,
    experiment_name: str = "fraud-detection/isolation-forest",
) -> tuple[IsolationForestModel, pd.DataFrame]:
    """Grid search sur IsolationForest avec évaluation AUC-PR et suivi MLflow.

    Chaque combinaison est loggée dans un run MLflow imbriqué (``nested=True``).
    Quand appelée depuis ``main()``, elle s'exécute à l'intérieur du run parent
    déjà actif.  Quand appelée directement (notebook, test), elle crée son propre
    contexte MLflow.

    L'entraînement est **non supervisé** : seul ``X_train`` (transactions normales)
    est passé au ``fit``.  ``y_val`` sert uniquement à calculer l'AUC-PR pour
    *sélectionner* le meilleur modèle.

    Args:
        X_train: Features d'entraînement, forme ``(n_train, n_features)``.
            Doit contenir **uniquement des transactions normales** (one-class).
        X_val: Features de validation, forme ``(n_val, n_features)``.
            Contient normal + fraudes.
        y_val: Labels binaires de validation, forme ``(n_val,)``
            (0 = normal, 1 = fraude).
        param_grid: Dictionnaire ``{param: [valeur, ...]}`` compatible
            ``sklearn.model_selection.ParameterGrid``.
        experiment_name: Nom de l'expérience MLflow.  Ignoré si un run
            parent est déjà actif (les runs imbriqués en héritent).

    Returns:
        Tuple ``(best_model, results_df)`` :

        - ``best_model`` : instance ``IsolationForestModel`` avec les meilleurs
          hyperparamètres, déjà entraînée sur ``X_train``.
        - ``results_df`` : ``pd.DataFrame`` trié par ``aucpr_val`` décroissant,
          colonnes = ``[n_estimators, max_samples, contamination,
          aucpr_val, train_time_s]``.

    Raises:
        ValueError: Si ``param_grid`` est vide.

    Example:
        >>> best, df = grid_search_iforest(X_tr, X_val, y_val, PARAM_GRID)
        >>> print(df[["n_estimators", "contamination", "aucpr_val"]].head())
    """
    combinations = list(ParameterGrid(param_grid))
    if not combinations:
        raise ValueError("param_grid est vide — aucune combinaison à tester.")

    n_comb = len(combinations)
    _logger.info(
        "Grid search IForest : %d combinaison(s) | X_train=%s | X_val=%s (%d fraudes)",
        n_comb, X_train.shape, X_val.shape, int(y_val.sum()),
    )

    # Si aucun run actif, on crée le contexte MLflow ici (appel standalone).
    if not mlflow.active_run():
        mlflow.set_experiment(experiment_name)

    records: list[dict[str, Any]] = []
    best_aucpr = -1.0
    best_model: IsolationForestModel | None = None
    best_params: dict[str, Any] = {}

    for i, params in enumerate(combinations, start=1):
        run_name = (
            f"if"
            f"_n{params['n_estimators']}"
            f"_s{params['max_samples']}"
            f"_c{params['contamination']}"
        )
        _logger.info("[%2d/%2d] %s", i, n_comb, run_name)

        with mlflow.start_run(run_name=run_name, nested=True):
            # Log hyperparamètres
            mlflow.log_params(params)
            mlflow.set_tag("model_type", "isolation_forest")

            # ── Entraînement non supervisé ───────────────────────────────
            t0 = time.perf_counter()
            model = IsolationForestModel(
                n_estimators=int(params["n_estimators"]),
                max_samples=params["max_samples"],
                contamination=params["contamination"],
                random_state=42,
            )
            model.fit(X_train)
            train_time = time.perf_counter() - t0

            # ── Évaluation AUC-PR sur val ────────────────────────────────
            # anomaly_score ∈ [0, 1], 1 = anormal. average_precision_score
            # attend des scores où valeur élevée = classe positive (fraude).
            scores_val = model.anomaly_score(X_val)
            aucpr = float(average_precision_score(y_val, scores_val))

            mlflow.log_metric("aucpr_val", aucpr)
            mlflow.log_metric("train_time_s", round(train_time, 3))

            _logger.info("  → AUC-PR val = %.4f  (train %.1fs)", aucpr, train_time)

        record: dict[str, Any] = {
            **params,
            "aucpr_val": aucpr,
            "train_time_s": round(train_time, 3),
        }
        records.append(record)

        if aucpr > best_aucpr:
            best_aucpr = aucpr
            best_model = model
            best_params = dict(params)

    results_df = (
        pd.DataFrame(records)
        .sort_values("aucpr_val", ascending=False)
        .reset_index(drop=True)
    )

    _logger.info(
        "Meilleur modèle → AUC-PR val = %.4f | params = %s",
        best_aucpr, best_params,
    )

    assert best_model is not None  # garanti car combinations non vide
    return best_model, results_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée CLI pour l'entraînement IForest avec grid search MLflow.

    Étapes :

    1. Charge ``default.yaml`` + ``iforest.yaml`` et les fusionne.
    2. Charge les parquets Phase 02 (``train.parquet``, ``val.parquet``).
    3. Ouvre un **run parent** MLflow avec le tag ``best_model=true``.
    4. Appelle :func:`grid_search_iforest` — chaque combinaison crée un
       **run imbriqué** (``nested=True``) sous le parent.
    5. Logge les meilleurs hyperparamètres et l'AUC-PR dans le run parent.
    6. Sauvegarde le meilleur modèle dans
       ``checkpoints/iforest/<output_filename>``.

    Args:
        argv: Arguments CLI (``None`` → ``sys.argv``).

    Returns:
        Code de retour : ``0`` = succès, ``1`` = erreur.
    """
    parser = argparse.ArgumentParser(
        description="Entraînement Isolation Forest avec grid search + MLflow.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "configs" / "iforest.yaml",
        help="Chemin vers configs/iforest.yaml.",
    )
    args = parser.parse_args(argv)

    # ── Config ───────────────────────────────────────────────────────────────
    try:
        cfg = _load_config(args.config)
    except FileNotFoundError as exc:
        _logger.error("%s", exc)
        return 1

    seed: int = cfg.get("seed", 42)
    set_seed(seed)

    paths_cfg     = cfg.get("paths", {})
    model_cfg     = cfg.get("model", {})
    training_cfg  = cfg.get("training", {})
    mlflow_cfg    = cfg.get("mlflow", {})
    dataset_cfg   = cfg.get("dataset", {})

    processed_dir    = _ROOT / paths_cfg.get("data_processed", "data/processed") / "kaggle"
    checkpoints_dir  = _ROOT / paths_cfg.get("checkpoints", "checkpoints") / "iforest"
    output_filename  = training_cfg.get("output_filename", "model.joblib")
    output_path      = checkpoints_dir / output_filename
    label_col        = dataset_cfg.get("target_column", "Class")
    experiment_name  = mlflow_cfg.get("experiment_name", "fraud-detection/isolation-forest")
    param_grid       = training_cfg.get("param_grid", PARAM_GRID)

    # Tracking URI : config YAML > variable d'env > default MLflow local
    tracking_uri = mlflow_cfg.get("tracking_uri") or cfg.get("logging", {}).get(
        "mlflow_tracking_uri"
    )
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    _logger.info("Config chargée depuis %s", args.config)
    _logger.info("Experiment MLflow   : %s", experiment_name)
    _logger.info("Tracking URI        : %s", mlflow.get_tracking_uri())
    _logger.info("Données             : %s", processed_dir)
    _logger.info("Sortie modèle       : %s", output_path)

    # ── Chargement des données ────────────────────────────────────────────────
    try:
        X_train, _ = _load_split(processed_dir, "train", _CCF_FEATURE_COLS, label_col)
        X_val, y_val = _load_split(processed_dir, "val", _CCF_FEATURE_COLS, label_col)
    except (FileNotFoundError, KeyError) as exc:
        _logger.error("Erreur chargement données : %s", exc)
        return 1

    _logger.info(
        "Données chargées — train : %d samples | val : %d samples (%d fraudes)",
        len(X_train), len(X_val), int(y_val.sum()),
    )

    # ── Run parent MLflow + grid search ──────────────────────────────────────
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="iforest_grid_search") as parent_run:
        # Contexte général du run parent
        mlflow.set_tag("best_model", "true")
        mlflow.set_tag("model_type", "isolation_forest")
        mlflow.set_tag("dataset", dataset_cfg.get("name", "ccf"))
        mlflow.set_tag("phase", "training")
        mlflow.log_params({
            "seed": seed,
            "n_train": len(X_train),
            "n_val": len(X_val),
            "n_val_fraud": int(y_val.sum()),
            "n_features": len(_CCF_FEATURE_COLS),
            "n_combinations": len(list(ParameterGrid(param_grid))),
        })

        # ── Grid search (runs imbriqués) ──────────────────────────────────
        try:
            best_model, results_df = grid_search_iforest(
                X_train, X_val, y_val,
                param_grid,
                experiment_name=experiment_name,
            )
        except Exception as exc:
            _logger.error("Échec du grid search : %s", exc)
            mlflow.set_tag("status", "failed")
            return 1

        # ── Log du meilleur run dans le parent ────────────────────────────
        best_row = results_df.iloc[0]
        best_params_logged = {
            k: best_row[k]
            for k in ["n_estimators", "max_samples", "contamination"]
            if k in best_row
        }
        mlflow.log_params({f"best_{k}": v for k, v in best_params_logged.items()})
        mlflow.log_metric("best_aucpr_val", float(best_row["aucpr_val"]))
        mlflow.log_metric("best_train_time_s", float(best_row["train_time_s"]))
        mlflow.set_tag("status", "completed")

        # ── Sauvegarde du meilleur modèle ─────────────────────────────────
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        best_model.save(output_path)

        try:
            mlflow.log_artifact(str(output_path), artifact_path="model")
        except Exception as exc:
            _logger.warning(
                "log_artifact ignoré (tracking distant non disponible?) : %s", exc
            )

        # ── Résumé final ──────────────────────────────────────────────────
        parent_run_id = parent_run.info.run_id
        _logger.info("=" * 64)
        _logger.info("Grid search terminé")
        _logger.info("  Meilleur AUC-PR val : %.4f", float(best_row["aucpr_val"]))
        _logger.info("  Paramètres          : %s", best_params_logged)
        _logger.info("  Modèle sauvegardé   : %s", output_path)
        _logger.info("  MLflow run ID       : %s", parent_run_id)
        _logger.info("=" * 64)

    # Résumé console (top 5)
    cols_show = ["n_estimators", "max_samples", "contamination", "aucpr_val", "train_time_s"]
    cols_show = [c for c in cols_show if c in results_df.columns]
    print("\n=== Résultats grid search — top 5 ===")
    print(results_df[cols_show].head().to_string(index=False))
    print(f"\nMeilleur modèle → {output_path}")
    print(f"MLflow run ID   → {parent_run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
