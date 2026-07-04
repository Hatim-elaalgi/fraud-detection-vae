"""Page "Alertes en direct" — simulation de flux de transactions en quasi temps-réel.

Rejoue `data/demo/kaggle_demo.parquet` transaction par transaction, à la
vitesse choisie par l'utilisateur, et score chaque nouvelle transaction avec
les modèles disponibles (`src/dashboard/utils/scoring.py`). Toutes les
données/modèles proviennent de `model_loader.py` (Prompt 06) — le scoring
lui-même est le seul calcul effectué sur cette page.

Note : le LSTM-AE ne peut pas scorer une transaction CCF isolée (voir
`scoring.py`) ; sa colonne affiche "N/A" et il ne participe pas au code
couleur.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
while not (_ROOT / "pyproject.toml").exists() and _ROOT.parent != _ROOT:
    _ROOT = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
import streamlit as st

from src.dashboard.utils.model_loader import (
    load_demo_data,
    load_iforest,
    load_lstm_ae,
    load_scalers,
    load_thresholds,
    load_vae,
)
from src.dashboard.utils.scoring import score_transaction
from src.dashboard.utils.sidebar import render_sidebar

st.set_page_config(page_title="Alertes en direct", page_icon="📊", layout="wide")
render_sidebar()

st.title("📊 Alertes en direct")
st.markdown(
    "Rejoue le jeu de démo transaction par transaction pour simuler un flux "
    "quasi temps-réel, scoré par les 3 modèles."
)
st.divider()

# ---------------------------------------------------------------------------
# Chargement (caché — model_loader.py, aucun recalcul ici)
# ---------------------------------------------------------------------------
demo_df = load_demo_data()
models = {"iforest": load_iforest(), "vae": load_vae(), "lstm_ae": load_lstm_ae()}
scalers = load_scalers()
thresholds = load_thresholds()

TAU_IFOREST = thresholds["IsolationForest"]["threshold"]
TAU_VAE = thresholds["VAE"]["threshold"]
N_TOTAL = len(demo_df)

# ---------------------------------------------------------------------------
# État de session
# ---------------------------------------------------------------------------
if "playing" not in st.session_state:
    st.session_state.playing = False
if "position" not in st.session_state:
    st.session_state.position = 0
if "history" not in st.session_state:
    st.session_state.history = []  # list[dict] — un élément par transaction traitée


def _classify(iforest_score: float, vae_score: float) -> tuple[str, str]:
    """Classe une transaction selon le ratio score/seuil le plus élevé.

    Zones : rouge si au moins un modèle dépasse son seuil (ratio ≥ 1.0),
    orange en zone d'incertitude (0.8 ≤ ratio < 1.0), vert sinon. Le
    LSTM-AE est exclu (non scorable sur CCF, voir scoring.py).
    """
    ratios = []
    if TAU_IFOREST > 0:
        ratios.append(iforest_score / TAU_IFOREST)
    if TAU_VAE > 0:
        ratios.append(vae_score / TAU_VAE)
    max_ratio = max(ratios) if ratios else 0.0

    if max_ratio >= 1.0:
        return "red", "🔴 Alerte"
    if max_ratio >= 0.8:
        return "orange", "🟠 Incertain"
    return "green", "🟢 Normal"


# ---------------------------------------------------------------------------
# Contrôles : vitesse, play/pause, reset
# ---------------------------------------------------------------------------
col_speed, col_play, col_reset = st.columns([2, 1, 1])

with col_speed:
    speed = st.slider(
        "Vitesse de simulation (transactions/seconde)",
        min_value=1, max_value=20, value=5, step=1,
    )

with col_play:
    st.write("")  # aligne verticalement le bouton avec le slider
    play_label = "⏸ Pause" if st.session_state.playing else "▶️ Play"
    if st.button(play_label, use_container_width=True):
        st.session_state.playing = not st.session_state.playing
        st.rerun()

with col_reset:
    st.write("")
    if st.button("🔄 Réinitialiser la simulation", use_container_width=True):
        st.session_state.playing = False
        st.session_state.position = 0
        st.session_state.history = []
        st.rerun()

st.divider()

# ---------------------------------------------------------------------------
# Tick de simulation : scorer UNE nouvelle transaction si playing=True
# ---------------------------------------------------------------------------
if st.session_state.playing:
    if st.session_state.position < N_TOTAL:
        row = demo_df.iloc[st.session_state.position]
        scores = score_transaction(row, models, scalers)
        color, label = _classify(scores["iforest"], scores["vae"])
        st.session_state.history.append(
            {
                "#": st.session_state.position,
                "Amount": float(row.get("Amount", float("nan"))),
                "Class (vérité terrain)": int(row.get("Class", -1)),
                "Score IForest": scores["iforest"],
                "Score VAE": scores["vae"],
                "Score LSTM-AE": "N/A",
                "Statut": label,
                "_color": color,
            }
        )
        st.session_state.position += 1
    else:
        st.session_state.playing = False
        st.info("Fin du jeu de démo atteinte — relancez après réinitialisation.", icon="🏁")

# ---------------------------------------------------------------------------
# Compteurs en direct
# ---------------------------------------------------------------------------
n_processed = len(st.session_state.history)
n_alerts = sum(1 for h in st.session_state.history if h["_color"] == "red")
alert_rate = (n_alerts / n_processed * 100) if n_processed > 0 else 0.0

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Transactions traitées", f"{n_processed} / {N_TOTAL}")
with col2:
    st.metric("Alertes déclenchées", n_alerts)
with col3:
    st.metric("Taux d'alerte", f"{alert_rate:.2f} %")

# ---------------------------------------------------------------------------
# Tableau des 20 dernières transactions — code couleur
# ---------------------------------------------------------------------------
st.markdown("### 20 dernières transactions")

if st.session_state.history:
    last_20 = st.session_state.history[-20:][::-1]  # plus récent en premier
    display_df = pd.DataFrame(last_20).drop(columns=["_color"])

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "#": st.column_config.NumberColumn("#", width="small"),
            "Amount": st.column_config.NumberColumn("Montant (€)", format="%.2f"),
            "Class (vérité terrain)": st.column_config.NumberColumn(
                "Fraude réelle", help="0 = normal, 1 = fraude (vérité terrain, connue a posteriori)"
            ),
            "Score IForest": st.column_config.NumberColumn(format="%.4f"),
            "Score VAE": st.column_config.NumberColumn(format="%.2f"),
            "Score LSTM-AE": st.column_config.TextColumn(
                "Score LSTM-AE", help="Non applicable : le LSTM-AE requiert des séquences PaySim (voir scoring.py)"
            ),
            "Statut": st.column_config.TextColumn("Statut", width="medium"),
        },
    )
    st.caption(
        "🟢 Normal · 🟠 Zone d'incertitude (score entre 80 % et 100 % du seuil retenu) · "
        "🔴 Alerte (score au-dessus du seuil retenu par au moins un modèle — "
        f"Isolation Forest : τ={TAU_IFOREST:.4f}, VAE : τ={TAU_VAE:.2f})."
    )
else:
    st.info("Cliquez sur ▶️ Play pour démarrer la simulation.", icon="ℹ️")

# ---------------------------------------------------------------------------
# Relance automatique si la simulation est en cours
# ---------------------------------------------------------------------------
if st.session_state.playing:
    time.sleep(1.0 / speed)
    st.rerun()
