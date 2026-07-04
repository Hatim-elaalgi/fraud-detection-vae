"""Explicabilité SHAP pour le VAE.

Utilise un KernelExplainer (ou GradientExplainer) sur la fonction de score
de reconstruction du VAE pour attribuer la contribution de chaque feature
au score d'anomalie d'une transaction donnée.
"""

from __future__ import annotations

import numpy as np


def explain_vae_score(model, background: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Retourne les valeurs SHAP pour le score de reconstruction du VAE sur x."""
    raise NotImplementedError
