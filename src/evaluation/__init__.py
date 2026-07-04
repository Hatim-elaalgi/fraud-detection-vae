"""Métriques et comparaison des modèles.

Calcule precision/recall/F1, AUC-ROC, AUC-PR adaptés au déséquilibre de
classe (0.17% de fraude sur CCF), et génère les tableaux comparatifs entre
Isolation Forest, VAE et LSTM-Autoencoder.
"""

from src.evaluation.comparison import (  # noqa: F401
    agreement_matrix,
    bootstrap_auc_ci,
    compare_models_bootstrap,
    extract_disagreement_cases,
)
from src.evaluation.threshold import (  # noqa: F401
    CostMatrix,
    find_optimal_threshold_cost,
    find_optimal_threshold_f1,
    find_optimal_threshold_youden,
    summarize_thresholds,
    threshold_sweep,
)
