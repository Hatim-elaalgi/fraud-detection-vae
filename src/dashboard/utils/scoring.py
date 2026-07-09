"""Scoring d'une transaction individuelle par les 3 modèles du dashboard.

Utilisé par la page "Alertes en direct" pour scorer, une transaction à la
fois, les nouvelles lignes qui arrivent dans la simulation de flux.

Limite connue — LSTM-AE non applicable aux transactions CCF isolées
-------------------------------------------------------------------
Le LSTM-AE de ce projet a été entraîné sur des **séquences PaySim** de 5
transactions consécutives par compte (`nameDest`), avec 6 features
comportementales propres à PaySim (montant log-transformé, écarts de
balance, ratio de montant, encodage cyclique du step — voir
`scripts/build_paysim_v2.py`). Le jeu de démo de cette page
(`data/demo/kaggle_demo.parquet`) est un échantillon de **Kaggle CCF** :
transactions isolées (pas de séquence par compte), 32 features différentes
(V1-V28 + Amount_log/Hour). Il n'existe donc aucune transformation honnête
qui permettrait au LSTM-AE de scorer une ligne CCF individuelle — ni le
schéma de features, ni la structure séquentielle ne correspondent. Plutôt
que de fabriquer un score dénué de sens, :func:`score_transaction` retourne
``float("nan")`` pour la clé ``"lstm_ae"``, à afficher comme "N/A" dans
l'interface.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent
while not (_ROOT / "pyproject.toml").exists() and _ROOT.parent != _ROOT:
    _ROOT = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.explainability.shap_utils import vae_score_fn

# Colonnes de features CCF (V1..V28 + variables d'ingénierie), définies
# localement pour NE PAS importer src.training (qui dépend de mlflow/yaml,
# absents de l'environnement d'exécution léger du dashboard en hébergement).
# Identique à ``_CCF_FEATURE_COLS`` de ``src/training/train_iforest.py``.
FEATURE_COLS: list[str] = (
    [f"V{i}" for i in range(1, 29)]
    + ["Amount_log", "Hour", "Hour_sin", "Hour_cos"]
)


def score_transaction(
    row: pd.Series,
    models: dict[str, Any],
    scalers: dict[str, Any],
) -> dict[str, float]:
    """Score une transaction CCF par Isolation Forest et VAE (LSTM-AE : N/A).

    Applique le prétraitement Phase 2 implicitement : ``row`` est une ligne
    de `data/demo/kaggle_demo.parquet`, un sous-ensemble déjà pré-scalé de
    `data/processed/kaggle/test.parquet` (mêmes 32 colonnes, même
    standardisation que celle utilisée à l'entraînement — voir notebooks
    07/08). *scalers* n'est donc **pas** ré-appliqué ici : le faire
    dupliquerait la standardisation et dégraderait fortement les scores
    (dégradation vérifiée empiriquement aux notebooks 16/17 : AUC-PR VAE
    0,467 → 0,113 en cas de double transformation). Le paramètre est
    conservé dans la signature pour respecter l'API demandée et pour un
    éventuel scénario futur où des transactions réellement brutes (non
    pré-scalées) seraient ingérées.

    Args:
        row: Une ligne de `data/demo/kaggle_demo.parquet` (contient au
            minimum les 32 colonnes de `FEATURE_COLS`).
        models: Dict avec les clés ``"iforest"``, ``"vae"``, ``"lstm_ae"``
            — instances retournées par `model_loader.load_iforest()` /
            `load_vae()` / `load_lstm_ae()`. Une valeur ``None`` pour une
            clé est traitée comme "modèle indisponible" (score NaN).
        scalers: Dict retourné par `model_loader.load_scalers()`. Accepté
            mais non utilisé sur ce jeu de démo déjà pré-scalé (voir
            ci-dessus).

    Returns:
        Dict ``{"iforest": float, "vae": float, "lstm_ae": float}``.
        ``iforest`` ∈ [0, 1] (1 = anormal), ``vae`` = MSE positive
        (élevé = anormal), ``lstm_ae`` = ``nan`` (non applicable, voir
        docstring du module).

    Example:
        >>> scores = score_transaction(demo_df.iloc[0], models, scalers)
        >>> scores["iforest"], scores["lstm_ae"]
        (0.1234, nan)
    """
    x = row[FEATURE_COLS].to_numpy(dtype=np.float64).reshape(1, -1)

    scores: dict[str, float] = {}

    iforest = models.get("iforest")
    scores["iforest"] = float(iforest.score(x)[0]) if iforest is not None else float("nan")

    vae = models.get("vae")
    if vae is not None:
        scores["vae"] = float(vae_score_fn(vae, x.astype(np.float32))[0])
    else:
        scores["vae"] = float("nan")

    # LSTM-AE : schéma de features et structure séquentielle incompatibles
    # avec une transaction CCF isolée — voir docstring du module.
    scores["lstm_ae"] = float("nan")

    return scores
