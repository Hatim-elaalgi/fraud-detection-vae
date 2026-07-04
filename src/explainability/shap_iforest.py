"""Explicabilité SHAP pour Isolation Forest.

Utilise un TreeExplainer SHAP, nativement adapté aux modèles à base
d'arbres, pour attribuer la contribution de chaque feature au score
d'anomalie d'Isolation Forest.
"""

from __future__ import annotations

import numpy as np


def explain_iforest_score(model, x: np.ndarray) -> np.ndarray:
    """Retourne les valeurs SHAP pour le score Isolation Forest sur x."""
    raise NotImplementedError
