"""Page "Comparaison des modèles" — courbes ROC/PR interactives et synthèse Phase 3.

Toutes les courbes viennent de `reports/tables/roc_pr_curves.json` et le
tableau de `reports/tables/final_comparison.csv` (`model_loader.py`) — aucun
recalcul sur cette page. Isolation Forest et VAE (Kaggle CCF) sont
superposés ; le LSTM-AE (PaySim) est traité séparément, sa structure
séquentielle et son dataset n'étant pas directement comparables aux deux
autres (voir `docs/05_results/section_lstm_paysim.md`, §5.4.1).
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
while not (_ROOT / "pyproject.toml").exists() and _ROOT.parent != _ROOT:
    _ROOT = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import plotly.graph_objects as go
import streamlit as st

from src.dashboard.utils.model_loader import load_final_comparison, load_roc_pr_curves
from src.dashboard.utils.sidebar import render_sidebar

st.set_page_config(page_title="Comparaison des modèles", page_icon="📈", layout="wide")
render_sidebar()

st.title("📈 Comparaison des modèles")
st.markdown(
    "Courbes ROC/PR interactives et tableau comparatif — reprises de "
    "`comparison_kaggle.json` (notebook 13) et `lstm_ae_evaluation.json` "
    "(notebook 14), aucun recalcul sur cette page."
)
st.divider()

curves = load_roc_pr_curves()
final_df = load_final_comparison()


def _roc_trace(model_key: str, name: str, color: str) -> go.Scatter:
    roc = curves[model_key]["roc"]
    return go.Scatter(
        x=roc["fpr"], y=roc["tpr"], mode="lines", name=name,
        line=dict(color=color, width=2.5),
        customdata=roc["thresholds"],
        hovertemplate=f"<b>{name}</b><br>τ = %{{customdata:.4f}}<br>FPR = %{{x:.4f}}<br>TPR = %{{y:.4f}}<extra></extra>",
    )


def _pr_trace(model_key: str, name: str, color: str) -> go.Scatter:
    pr = curves[model_key]["pr"]
    return go.Scatter(
        x=pr["recall"], y=pr["precision"], mode="lines", name=name,
        line=dict(color=color, width=2.5),
        customdata=pr["thresholds"],
        hovertemplate=f"<b>{name}</b><br>τ = %{{customdata:.4f}}<br>Recall = %{{x:.4f}}<br>Precision = %{{y:.4f}}<extra></extra>",
    )


def _layout(fig: go.Figure, xaxis: str, yaxis: str) -> None:
    fig.update_layout(
        xaxis_title=xaxis, yaxis_title=yaxis,
        xaxis_range=[-0.02, 1.02], yaxis_range=[-0.02, 1.05],
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font_color="#EAEAEA",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(t=40),
    )


# ---------------------------------------------------------------------------
# 1. ROC / PR — Isolation Forest vs VAE (Kaggle CCF)
# ---------------------------------------------------------------------------
st.markdown("### Isolation Forest vs VAE — Kaggle CCF")

col_roc, col_pr = st.columns(2)

with col_roc:
    fig_roc = go.Figure()
    fig_roc.add_trace(_roc_trace("IsolationForest", "Isolation Forest", "#3E7C8C"))
    fig_roc.add_trace(_roc_trace("VAE", "VAE", "#D4AF37"))
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Aléatoire",
        line=dict(color="#888888", width=1, dash="dash"), hoverinfo="skip",
    ))
    _layout(fig_roc, "Taux de faux positifs (FPR)", "Taux de vrais positifs (TPR)")
    fig_roc.update_layout(title="Courbe ROC")
    st.plotly_chart(fig_roc, use_container_width=True)

with col_pr:
    fraud_rate = float(final_df.loc[final_df["model"] == "Isolation Forest", "fraud_rate"].iloc[0])
    fig_pr = go.Figure()
    fig_pr.add_trace(_pr_trace("IsolationForest", "Isolation Forest", "#3E7C8C"))
    fig_pr.add_trace(_pr_trace("VAE", "VAE", "#D4AF37"))
    fig_pr.add_hline(
        y=fraud_rate, line_width=1, line_dash="dash", line_color="#888888",
        annotation_text=f"Prévalence ({fraud_rate:.4f})", annotation_position="top left",
    )
    _layout(fig_pr, "Rappel (Recall)", "Précision (Precision)")
    fig_pr.update_layout(title="Courbe Precision-Recall")
    st.plotly_chart(fig_pr, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# 2. Tableau comparatif complet
# ---------------------------------------------------------------------------
st.markdown("### Tableau comparatif complet")
st.caption("Cliquez sur un en-tête de colonne pour trier.")
st.dataframe(final_df, use_container_width=True, hide_index=True)

st.divider()

# ---------------------------------------------------------------------------
# 3. LSTM-AE / PaySim — section dédiée, non superposée
# ---------------------------------------------------------------------------
st.markdown("### LSTM-AE — PaySim (évaluation séparée)")
st.warning(
    "⚠️ **Non comparable directement** à Isolation Forest / VAE : le LSTM-AE "
    "est évalué sur **PaySim** (dataset différent, granularité différente — "
    "séquences de 5 transactions par compte, pas des transactions isolées), "
    "avec un taux de fraude natif différent. Voir "
    "`docs/05_results/section_lstm_paysim.md`, §5.4.1, pour la justification "
    "complète de cette évaluation séparée.",
    icon="⚠️",
)

col_roc_lstm, col_pr_lstm = st.columns(2)

with col_roc_lstm:
    fig_roc_lstm = go.Figure()
    fig_roc_lstm.add_trace(_roc_trace("LSTM-AE", "LSTM-AE (PaySim)", "#B5493A"))
    fig_roc_lstm.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Aléatoire",
        line=dict(color="#888888", width=1, dash="dash"), hoverinfo="skip",
    ))
    _layout(fig_roc_lstm, "Taux de faux positifs (FPR)", "Taux de vrais positifs (TPR)")
    fig_roc_lstm.update_layout(title="Courbe ROC — LSTM-AE")
    st.plotly_chart(fig_roc_lstm, use_container_width=True)

with col_pr_lstm:
    fraud_rate_ps = float(final_df.loc[final_df["model"] == "LSTM-AE", "fraud_rate"].iloc[0])
    fig_pr_lstm = go.Figure()
    fig_pr_lstm.add_trace(_pr_trace("LSTM-AE", "LSTM-AE (PaySim)", "#B5493A"))
    fig_pr_lstm.add_hline(
        y=fraud_rate_ps, line_width=1, line_dash="dash", line_color="#888888",
        annotation_text=f"Prévalence ({fraud_rate_ps:.4f})", annotation_position="top left",
    )
    _layout(fig_pr_lstm, "Rappel (Recall)", "Précision (Precision)")
    fig_pr_lstm.update_layout(title="Courbe Precision-Recall — LSTM-AE")
    st.plotly_chart(fig_pr_lstm, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# 4. Recommandation finale
# ---------------------------------------------------------------------------
st.markdown("### 🏁 Recommandation finale")

by_model = final_df.set_index("model")
if_row = by_model.loc["Isolation Forest"]
vae_row = by_model.loc["VAE"]
lstm_row = by_model.loc["LSTM-AE"]
cost_delta_pct = (1 - vae_row["total_cost"] / if_row["total_cost"]) * 100 if if_row["total_cost"] else 0.0
aucpr_gain_pct = (vae_row["auc_pr"] / if_row["auc_pr"] - 1) * 100 if if_row["auc_pr"] else 0.0

st.success(
    f"**Modèle recommandé (Kaggle CCF) : VAE**, au seuil cost-optimal "
    f"τ = {vae_row['threshold']:.4f}. Le VAE atteint une AUC-PR de "
    f"{vae_row['auc_pr']:.4f} contre {if_row['auc_pr']:.4f} pour Isolation "
    f"Forest (+{aucpr_gain_pct:.0f} %), avec un rappel supérieur "
    f"({vae_row['recall']:.1%} contre {if_row['recall']:.1%}) et un coût "
    f"opérationnel réduit de {cost_delta_pct:.0f} % "
    f"({vae_row['total_cost']:,.0f} € contre {if_row['total_cost']:,.0f} €). "
    f"Le LSTM-AE, évalué séparément sur PaySim (AUC-PR {lstm_row['auc_pr']:.4f}), "
    f"confirme l'apport de la modélisation séquentielle mais reste hors du "
    f"périmètre de cette recommandation (dataset et granularité différents).",
    icon="🏁",
)
st.caption(
    "Synthèse dérivée de `comparison_kaggle.json` (notebook 13) et "
    "`lstm_ae_evaluation.json` (notebook 14) ; le notebook de synthèse finale "
    "n'existe pas encore — cette recommandation en anticipe la conclusion à "
    "partir des résultats déjà établis."
)
