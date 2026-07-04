"""Page "Réglage du seuil" — exploration pédagogique de l'effet du seuil τ.

Recalcule en direct (via `src/evaluation/metrics.py` et
`src/evaluation/threshold.py`, aucune réimplémentation locale) l'effet du
seuil de décision sur Precision/Recall/F1/coût, pour Isolation Forest et
VAE, sur le jeu de démo.

Note sur l'échelle du slider : le slider est fixé à [0.0, 1.0] pour les deux
modèles (cohérence d'interface), mais les deux modèles ne vivent pas sur la
même échelle de score — Isolation Forest est déjà normalisé dans [0, 1] par
construction (`IsolationForestModel.score`), tandis que le VAE produit une
MSE de reconstruction non bornée (dizaines à centaines). Pour le VAE, la
position du slider est donc une position **relative** entre le score
minimum et maximum observés sur le jeu de démo ; le seuil réellement
appliqué (à l'échelle native du modèle) est affiché explicitement à côté
du slider.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
while not (_ROOT / "pyproject.toml").exists() and _ROOT.parent != _ROOT:
    _ROOT = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.utils.model_loader import (
    load_demo_data,
    load_iforest,
    load_thresholds,
    load_vae,
)
from src.dashboard.utils.scoring import FEATURE_COLS
from src.dashboard.utils.sidebar import render_sidebar
from src.evaluation.metrics import confusion_matrix_at_threshold
from src.evaluation.threshold import CostMatrix, threshold_sweep
from src.explainability.shap_utils import vae_score_fn

st.set_page_config(page_title="Réglage du seuil", page_icon="🎚️", layout="wide")
render_sidebar()

st.title("🎚️ Réglage du seuil")
st.markdown(
    "Explore l'effet du seuil de décision τ sur la precision, le rappel et "
    "le coût opérationnel, pour Isolation Forest et VAE, sur le jeu de démo."
)
st.divider()

# ---------------------------------------------------------------------------
# Chargement + scoring du jeu de démo (une fois, mis en cache)
# ---------------------------------------------------------------------------
demo_df = load_demo_data()
iforest_model = load_iforest()
vae_model = load_vae()
thresholds_json = load_thresholds()

y_true = demo_df["Class"].to_numpy(np.int32)
X = demo_df[FEATURE_COLS].to_numpy(np.float64)


@st.cache_data(show_spinner="Scoring du jeu de démo…")
def _score_demo_set(_iforest_model, _vae_model, X_features: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "Isolation Forest": _iforest_model.score(X_features),
        "VAE": vae_score_fn(_vae_model, X_features.astype(np.float32)),
    }


all_scores = _score_demo_set(iforest_model, vae_model, X)

MODEL_CONFIG = {
    "Isolation Forest": {
        "scores": all_scores["Isolation Forest"],
        "tau_phase3": thresholds_json["IsolationForest"]["threshold"],
        "cost_fn": thresholds_json["IsolationForest"]["cost_fn"],
        "cost_fp": thresholds_json["IsolationForest"]["cost_fp"],
        "normalized": True,   # déjà dans [0, 1]
    },
    "VAE": {
        "scores": all_scores["VAE"],
        "tau_phase3": thresholds_json["VAE"]["threshold"],
        "cost_fn": thresholds_json["VAE"]["cost_fn"],
        "cost_fp": thresholds_json["VAE"]["cost_fp"],
        "normalized": False,  # MSE non bornée — slider = position relative
    },
}

# ---------------------------------------------------------------------------
# 1. Sélecteur de modèle
# ---------------------------------------------------------------------------
model_name = st.selectbox("Modèle", list(MODEL_CONFIG.keys()))
cfg = MODEL_CONFIG[model_name]
scores = cfg["scores"]
score_min, score_max = float(scores.min()), float(scores.max())

slider_key = f"tau_slider_{model_name.replace(' ', '_')}"

if cfg["normalized"]:
    default_slider = float(np.clip(cfg["tau_phase3"], 0.0, 1.0))
else:
    span = score_max - score_min
    default_slider = float(np.clip((cfg["tau_phase3"] - score_min) / span, 0.0, 1.0)) if span > 0 else 0.5

if slider_key not in st.session_state:
    st.session_state[slider_key] = default_slider

# ---------------------------------------------------------------------------
# 2. Slider τ + bouton de réinitialisation
# ---------------------------------------------------------------------------
col_slider, col_reset = st.columns([3, 1])

with col_reset:
    st.write("")
    st.write("")
    if st.button("↩️ Revenir au seuil recommandé", use_container_width=True):
        st.session_state[slider_key] = default_slider
        st.rerun()

with col_slider:
    slider_value = st.slider(
        "Seuil τ (position relative, 0.0 = min observé, 1.0 = max observé)"
        if not cfg["normalized"] else "Seuil τ",
        min_value=0.0, max_value=1.0, step=0.01,
        key=slider_key,
    )

# Seuil à l'échelle native du modèle
if cfg["normalized"]:
    tau_actual = slider_value
else:
    tau_actual = score_min + slider_value * (score_max - score_min)
    st.caption(
        f"Seuil τ effectif (échelle native VAE, MSE) : **{tau_actual:.4f}** "
        f"— plage observée sur le jeu de démo : [{score_min:.4f}, {score_max:.4f}]"
    )

is_default = abs(slider_value - default_slider) < 1e-9
st.caption(
    f"Seuil retenu en Phase 3 : τ = {cfg['tau_phase3']:.4f}"
    + ("  ·  ✅ seuil actuel = seuil recommandé" if is_default else "  ·  ⚠️ seuil actuel ≠ seuil recommandé")
)

st.divider()

# ---------------------------------------------------------------------------
# 3. Métriques recalculées en direct
# ---------------------------------------------------------------------------
cm = confusion_matrix_at_threshold(y_true, scores, tau_actual)
cost = CostMatrix(cost_fn=cfg["cost_fn"], cost_fp=cfg["cost_fp"])
total_cost = cost.total_cost(cm["FN"], cm["FP"])

st.markdown("### Métriques au seuil sélectionné")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Precision", f"{cm['precision']:.4f}")
c2.metric("Recall", f"{cm['recall']:.4f}")
c3.metric("F1", f"{cm['f1']:.4f}")
c4.metric("Faux positifs", f"{cm['FP']}")
c5.metric("Faux négatifs", f"{cm['FN']}")
c6.metric("Coût total estimé", f"{total_cost:,.0f}", help=f"cost_fn={cost.cost_fn}, cost_fp={cost.cost_fp}")

st.divider()

# ---------------------------------------------------------------------------
# 4. Courbe Precision/Recall en fonction de τ
# ---------------------------------------------------------------------------
st.markdown("### Precision / Recall en fonction de τ")
st.caption(
    "Sweep recalculé sur le jeu de démo avec `threshold_sweep` "
    "(`src/evaluation/threshold.py`) — même méthode qu'au notebook 12, "
    "mais rejoué ici : le sweep fin (200 points) n'a pas été persisté par "
    "le notebook 12, seul le seuil final résumé l'a été "
    "(`thresholds_final.json`)."
)


@st.cache_data(show_spinner="Calcul du sweep de seuil…")
def _sweep(scores_array: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    # scores_array doit être hashé (pas de préfixe "_") pour que le cache
    # distingue correctement Isolation Forest et VAE.
    return threshold_sweep(y, scores_array, n_thresholds=200)


sweep_df = _sweep(scores, y_true)

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=sweep_df["threshold"], y=sweep_df["precision"],
    mode="lines", name="Precision", line=dict(color="#D4AF37", width=2.5),
))
fig.add_trace(go.Scatter(
    x=sweep_df["threshold"], y=sweep_df["recall"],
    mode="lines", name="Recall", line=dict(color="#3E7C8C", width=2.5),
))
fig.add_vline(
    x=tau_actual, line_width=2, line_dash="dash", line_color="#B5493A",
    annotation_text=f"τ = {tau_actual:.4f}", annotation_position="top",
)
fig.update_layout(
    xaxis_title=f"Seuil τ (échelle native — {model_name})",
    yaxis_title="Score",
    yaxis_range=[0, 1.05],
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font_color="#EAEAEA",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# 6. Note explicative
# ---------------------------------------------------------------------------
st.info(
    "**Ce réglage est exploratoire et pédagogique.** Il permet de visualiser "
    "concrètement le compromis precision/rappel/coût, sur l'échantillon de "
    "démo. Le seuil de **production** reste celui documenté et justifié "
    "dans le rapport (Phase 3, `reports/tables/thresholds_final.json`), "
    "calibré sur le jeu de test complet selon la méthode du coût métier "
    "(notebook 12) — pas celui affiché ici après un déplacement de slider.",
    icon="🎓",
)
