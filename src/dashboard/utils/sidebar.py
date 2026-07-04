"""Sidebar commune à toutes les pages du dashboard.

Affiche le logo/titre du projet, un statut de chargement pour chacun des
3 modèles, et un lien de téléchargement vers le rapport PDF final.

Le statut ✓/✗ des modèles délègue à
``src.dashboard.utils.model_loader.check_all_loaded()`` : un chargement
réel (pas une simple vérification de présence de fichier), mis en cache
5 secondes pour rester bon marché sur des reruns fréquents.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


def _find_project_root() -> Path:
    """Remonte l'arborescence depuis ce fichier jusqu'à trouver pyproject.toml."""
    path = Path(__file__).resolve().parent
    while not (path / "pyproject.toml").exists() and path.parent != path:
        path = path.parent
    return path


ROOT = _find_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dashboard.utils.model_loader import check_all_loaded  # noqa: E402

# Les 3 modèles affichés dans la section "État des modèles" de la sidebar —
# sous-ensemble des composants vérifiés par check_all_loaded() (qui couvre
# aussi les scalers, les données de démo et les seuils).
_MODEL_NAMES = ["Isolation Forest", "VAE", "LSTM-AE"]

_REPORT_DIR = ROOT / "reports" / "final_pdf"


def render_sidebar() -> None:
    """Affiche la sidebar commune : logo, statut modèles, lien rapport.

    À appeler en tête de chaque page (après ``st.set_page_config``). La
    navigation entre pages elle-même est injectée automatiquement par
    Streamlit au-dessus de ce contenu (mécanisme natif ``pages/``).

    Example:
        >>> st.set_page_config(page_title="Vue d'ensemble", page_icon="🏠")
        >>> render_sidebar()
    """
    with st.sidebar:
        st.markdown("## 🏦 Détection de Fraude")
        st.caption("PFE — VAE · Isolation Forest · LSTM-AE")
        st.divider()

        st.markdown("### État des modèles")
        status = check_all_loaded()
        for name in _MODEL_NAMES:
            if status.get(name):
                st.markdown(f"✅ **{name}**")
            else:
                st.markdown(f"❌ **{name}** *(échec de chargement)*")

        st.divider()

        st.markdown("### Rapport")
        pdf_files = sorted(_REPORT_DIR.glob("*.pdf")) if _REPORT_DIR.exists() else []
        if pdf_files:
            report_path = pdf_files[0]
            with open(report_path, "rb") as f:
                st.download_button(
                    "📄 Télécharger le rapport PDF",
                    data=f.read(),
                    file_name=report_path.name,
                    mime="application/pdf",
                    use_container_width=True,
                )
        else:
            st.caption("📄 Rapport PDF non encore disponible.")

        st.divider()
        st.caption("v0.2.0 — squelette multi-page")
