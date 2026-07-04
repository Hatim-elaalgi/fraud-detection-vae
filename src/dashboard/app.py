"""Point d'entrée principal du dashboard Streamlit.

Page d'accueil minimale : configure l'application puis redirige
immédiatement vers la page "Vue d'ensemble" (dashboard/pages/). Toute la
logique métier vit dans les pages — ce fichier ne fait que router.

Lance via : streamlit run src/dashboard/app.py
Ou        : make dashboard
"""

from __future__ import annotations

import streamlit as st

# Doit être le tout premier appel Streamlit du script.
st.set_page_config(
    layout="wide",
    page_title="Détection de Fraude — VAE",
    page_icon="🏦",
)

st.switch_page("pages/1_🏠_Vue_d_ensemble.py")
