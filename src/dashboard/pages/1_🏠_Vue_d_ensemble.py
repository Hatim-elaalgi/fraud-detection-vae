"""Page "Vue d'ensemble" — page d'accueil réelle du dashboard.

app.py redirige ici via st.switch_page. Affiche un résumé haut niveau des
3 modèles (métriques clés, tableau comparatif, graphique) et sert de point
de départ vers les 4 autres pages. Toutes les données proviennent de
`src/dashboard/utils/model_loader.py` (Prompt 06) — aucun recalcul ici,
uniquement de l'affichage.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
while not (_ROOT / "pyproject.toml").exists() and _ROOT.parent != _ROOT:
    _ROOT = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import plotly.express as px
import streamlit as st

from src.dashboard.utils.model_loader import (
    check_all_loaded,
    load_demo_data,
    load_final_comparison,
)
from src.dashboard.utils.sidebar import render_sidebar

st.set_page_config(page_title="Vue d'ensemble", page_icon="🏠", layout="wide")
render_sidebar()

# ---------------------------------------------------------------------------
# 1. En-tête
# ---------------------------------------------------------------------------
st.title("🏦 Détection de Fraude — VAE, Isolation Forest & LSTM-AE")
st.markdown(
    "Détection de fraude dans les transactions bancaires par des méthodes de "
    "détection d'anomalies non supervisées, motivée par l'extrême rareté des "
    "transactions frauduleuses (≈0,17 % sur Kaggle CCF) — comparaison de "
    "**3 modèles** (Isolation Forest, VAE, LSTM-AE) sur **3 datasets** "
    "(Kaggle CCF, PaySim, IEEE-CIS)."
)
st.divider()

# ---------------------------------------------------------------------------
# 2. Métriques clés
# ---------------------------------------------------------------------------
demo_df = load_demo_data()
comparison_df = load_final_comparison()
model_status = check_all_loaded()

n_transactions = len(demo_df)
fraud_rate = demo_df["Class"].mean() * 100 if "Class" in demo_df.columns else float("nan")

_model_names = ["Isolation Forest", "VAE", "LSTM-AE"]
n_active_models = sum(1 for name in _model_names if model_status.get(name))

best_row = comparison_df.loc[comparison_df["auc_pr"].idxmax()]

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Transactions (jeu de démo)", f"{n_transactions:,}")
with col2:
    st.metric("Taux de fraude (démo)", f"{fraud_rate:.2f} %")
with col3:
    st.metric("Modèles actifs", f"{n_active_models} / {len(_model_names)}")
with col4:
    st.metric(
        "Meilleur AUC-PR",
        f"{best_row['auc_pr']:.4f}",
        help=f"{best_row['model']} sur {best_row['dataset']}",
    )

st.divider()

# ---------------------------------------------------------------------------
# 3. Tableau comparatif condensé
# ---------------------------------------------------------------------------
st.markdown("### Comparaison des modèles (Phase 3)")
st.caption(
    "⚠️ Isolation Forest et VAE sont évalués sur Kaggle CCF, le LSTM-AE sur "
    "PaySim — des populations différentes, non directement comparables terme "
    "à terme (voir colonne `dataset`)."
)
st.dataframe(
    comparison_df[
        ["model", "dataset", "auc_roc", "auc_pr", "precision", "recall", "f1"]
    ],
    use_container_width=True,
    hide_index=True,
)

# ---------------------------------------------------------------------------
# 4. Graphique Plotly — AUC-PR par modèle
# ---------------------------------------------------------------------------
fig = px.bar(
    comparison_df,
    x="model",
    y="auc_pr",
    color="model",
    text="auc_pr",
    labels={"model": "Modèle", "auc_pr": "AUC-PR"},
    title="AUC-PR par modèle",
    color_discrete_sequence=["#D4AF37", "#3E7C8C", "#B5493A"],
)
fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
fig.update_layout(
    showlegend=False,
    yaxis_range=[0, comparison_df["auc_pr"].max() * 1.25],
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font_color="#EAEAEA",
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# 5. Comment utiliser ce dashboard
# ---------------------------------------------------------------------------
st.markdown("### Comment utiliser ce dashboard")

st.markdown("- 📊 **Alertes en direct** — liste des transactions suspectes triées par score, pour un tri manuel rapide.")
st.page_link("pages/2_📊_Alertes_en_direct.py", label="Aller aux Alertes en direct", icon="📊")

st.markdown("- 🧾 **Détail transaction** — inspecte une transaction précise : features brutes, scores des 3 modèles, explication SHAP.")
st.page_link("pages/3_🧾_Détail_transaction.py", label="Aller au Détail transaction", icon="🧾")

st.markdown("- 🎚️ **Réglage du seuil** — explore l'effet du seuil de décision τ sur precision/rappel/coût, pour Isolation Forest et VAE.")
st.page_link("pages/4_🎚️_Réglage_du_seuil.py", label="Aller au Réglage du seuil", icon="🎚️")

st.markdown("- 📈 **Comparaison des modèles** — courbes ROC/PR et métriques détaillées pour situer chaque modèle l'un par rapport à l'autre.")
st.page_link("pages/5_📈_Comparaison_des_modèles.py", label="Aller à la Comparaison des modèles", icon="📈")
