"""Page "Détail transaction" — inspection complète d'une transaction du jeu de démo.

Sélection d'une transaction (index, ou raccourcis aléatoires fraude/normal),
affichage de ses features brutes, de son score par les 3 modèles, de son
explication SHAP (Isolation Forest toujours ; VAE seulement pour
l'échantillon précalculé, coût de KernelExplainer oblige — voir notebooks
16/17), et d'un verdict textuel généré à partir des seuils retenus et des
top features SHAP.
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
import shap
import streamlit as st

from src.dashboard.utils.model_loader import (
    load_demo_data,
    load_iforest,
    load_scalers,
    load_thresholds,
    load_vae,
)
from src.dashboard.utils.scoring import FEATURE_COLS, score_transaction
from src.dashboard.utils.shap_display import render_shap_waterfall
from src.dashboard.utils.sidebar import render_sidebar
from src.explainability.shap_utils import (
    build_iforest_explainer,
    build_vae_explainer,
    explain_instance,
    top_features_from_shap,
    vae_score_fn,
)

st.set_page_config(page_title="Détail transaction", page_icon="🧾", layout="wide")
render_sidebar()

st.title("🧾 Détail transaction")
st.markdown(
    "Inspecte une transaction précise du jeu de démo : features brutes, "
    "score de chaque modèle, et explication SHAP."
)
st.divider()

# ---------------------------------------------------------------------------
# Chargement (caché — model_loader.py, aucun recalcul hors scoring/SHAP)
# ---------------------------------------------------------------------------
demo_df = load_demo_data()
iforest_model = load_iforest()
vae_model = load_vae()
scalers = load_scalers()
thresholds = load_thresholds()

TAU_IFOREST = thresholds["IsolationForest"]["threshold"]
TAU_VAE = thresholds["VAE"]["threshold"]
N_TOTAL = len(demo_df)

models = {"iforest": iforest_model, "vae": vae_model, "lstm_ae": None}

iforest_explainer = build_iforest_explainer(iforest_model)
vae_background = demo_df.loc[demo_df["Class"] == 0, FEATURE_COLS].to_numpy(dtype=np.float32)
vae_explainer = build_vae_explainer(vae_model, vae_background, n_background=100)


@st.cache_data(show_spinner="Préparation de l'échantillon SHAP VAE précalculé…")
def _vae_precomputed_sample(demo: pd.DataFrame, _vae_model) -> tuple[set[int], int]:
    """Reproduit la méthodologie du notebook 17 (25 fraudes les plus
    fortement scorées + 25 normales aléatoires, seed=42) sur le jeu de
    démo — dont l'indexation ne correspond pas à celle du test set complet
    utilisé au notebook 17, d'où ce recalcul plutôt qu'une réutilisation
    directe des indices d'origine.

    Retourne aussi l'index de la fraude la plus fortement scorée, utilisé
    comme transaction affichée par défaut (garantit un waterfall VAE dès le
    premier chargement plutôt que le message "non précalculé")."""
    fraud_idx = demo.index[demo["Class"] == 1].to_numpy()
    normal_idx = demo.index[demo["Class"] == 0].to_numpy()

    X_fraud = demo.loc[fraud_idx, FEATURE_COLS].to_numpy(dtype=np.float32)
    fraud_scores = vae_score_fn(_vae_model, X_fraud)
    order = np.argsort(fraud_scores)[::-1]
    top25_fraud = fraud_idx[order[:25]]
    best_fraud_idx = int(fraud_idx[order[0]])

    rng = np.random.default_rng(42)
    sample25_normal = rng.choice(normal_idx, size=min(25, len(normal_idx)), replace=False)

    precomputed = set(top25_fraud.tolist()) | set(sample25_normal.tolist())
    return precomputed, best_fraud_idx


VAE_PRECOMPUTED, DEFAULT_SHOWCASE_INDEX = _vae_precomputed_sample(demo_df, vae_model)

# ---------------------------------------------------------------------------
# 1. Sélecteur de transaction
# ---------------------------------------------------------------------------
if "selected_index" not in st.session_state:
    # Par défaut : la fraude la plus fortement scorée par le VAE, à la fois
    # signalée par les modèles et dans l'échantillon SHAP précalculé — la
    # page affiche donc un exemple complet dès le chargement.
    st.session_state.selected_index = DEFAULT_SHOWCASE_INDEX

col_select, col_fraud, col_normal = st.columns([2, 1, 1])

with col_fraud:
    st.write("")
    fraud_clicked = st.button("🎲 Transaction frauduleuse aléatoire", use_container_width=True)
with col_normal:
    st.write("")
    normal_clicked = st.button("🎲 Transaction normale aléatoire", use_container_width=True)

if fraud_clicked:
    fraud_positions = demo_df.index[demo_df["Class"] == 1].to_numpy()
    st.session_state.selected_index = int(np.random.default_rng().choice(fraud_positions))
if normal_clicked:
    normal_positions = demo_df.index[demo_df["Class"] == 0].to_numpy()
    st.session_state.selected_index = int(np.random.default_rng().choice(normal_positions))

with col_select:
    idx = st.number_input(
        "Index de la transaction (jeu de démo)",
        min_value=0, max_value=N_TOTAL - 1, step=1,
        key="selected_index",
    )

row = demo_df.loc[idx]
st.divider()

# ---------------------------------------------------------------------------
# 2. Features brutes (transposé, une colonne)
# ---------------------------------------------------------------------------
st.markdown("### Features de la transaction")
st.dataframe(row.to_frame(name=f"Transaction #{idx}"), use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# 3. Scores des 3 modèles
# ---------------------------------------------------------------------------
st.markdown("### Scores d'anomalie")

scores = score_transaction(row, models, scalers)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Score Isolation Forest", f"{scores['iforest']:.4f}", help=f"Seuil retenu : {TAU_IFOREST:.4f}")
    st.caption("🔴 Au-dessus du seuil" if scores["iforest"] > TAU_IFOREST else "🟢 Sous le seuil")
with col2:
    st.metric("Score VAE", f"{scores['vae']:.2f}", help=f"Seuil retenu : {TAU_VAE:.2f}")
    st.caption("🔴 Au-dessus du seuil" if scores["vae"] > TAU_VAE else "🟢 Sous le seuil")
with col3:
    st.metric("Score LSTM-AE", "N/A")
    st.caption("Séquentiel (PaySim) — non applicable à une transaction CCF isolée.")

st.divider()

# ---------------------------------------------------------------------------
# 4. Waterfall SHAP
# ---------------------------------------------------------------------------
st.markdown("### Explication SHAP")

x_row = row[FEATURE_COLS].to_numpy(dtype=np.float64).reshape(1, -1)

col_if, col_vae = st.columns(2)

if_explanation: shap.Explanation
vae_explanation: shap.Explanation | None = None

with col_if:
    st.markdown("#### Isolation Forest *(exact — TreeSHAP)*")
    if_batch = explain_instance(iforest_explainer, x_row)
    if_explanation = shap.Explanation(
        values=if_batch.values[0],
        base_values=if_batch.base_values[0],
        data=if_batch.data[0],
        feature_names=FEATURE_COLS,
    )
    fig_if = render_shap_waterfall(if_explanation, FEATURE_COLS)
    st.pyplot(fig_if, use_container_width=True)

with col_vae:
    st.markdown("#### VAE *(approximatif — KernelExplainer)*")
    if idx in VAE_PRECOMPUTED:
        vae_batch = explain_instance(vae_explainer, x_row.astype(np.float32), nsamples=200)
        vae_explanation = shap.Explanation(
            values=vae_batch.values[0],
            base_values=vae_batch.base_values[0],
            data=vae_batch.data[0],
            feature_names=FEATURE_COLS,
        )
        fig_vae = render_shap_waterfall(vae_explanation, FEATURE_COLS)
        st.pyplot(fig_vae, use_container_width=True)
    else:
        st.markdown("*(pas de waterfall pour cette transaction)*")
        st.caption(
            "Le SHAP VAE n'est précalculé que sur un échantillon ciblé de "
            "50 transactions (coût de KernelExplainer, voir notebook 17), "
            "pas sur l'ensemble du jeu de démo. Revenez à la transaction "
            "par défaut ou explorez d'autres index pour retomber sur un "
            "exemple couvert."
        )

st.divider()

# ---------------------------------------------------------------------------
# 5. Verdict textuel
# ---------------------------------------------------------------------------
st.markdown("### Verdict")

flagged = []
if scores["iforest"] > TAU_IFOREST:
    flagged.append("Isolation Forest")
if scores["vae"] > TAU_VAE:
    flagged.append("VAE")

if not flagged:
    verdict = (
        "Cette transaction n'est signalée par aucun des modèles applicables "
        "(Isolation Forest, VAE) au seuil retenu."
    )
else:
    parts = []
    if "Isolation Forest" in flagged:
        top2 = top_features_from_shap(if_explanation, FEATURE_COLS, k=2)["feature"].tolist()
        parts.append(f"**Isolation Forest** (principalement `{top2[0]}` et `{top2[1]}`)")
    if "VAE" in flagged:
        if vae_explanation is not None:
            top2 = top_features_from_shap(vae_explanation, FEATURE_COLS, k=2)["feature"].tolist()
            parts.append(f"**VAE** (principalement `{top2[0]}` et `{top2[1]}`)")
        else:
            parts.append(
                "**VAE** (top features indisponibles — SHAP non précalculé pour cette transaction)"
            )
    verdict = "Cette transaction est signalée par " + " et ".join(parts) + " au seuil retenu."

st.markdown(verdict)
