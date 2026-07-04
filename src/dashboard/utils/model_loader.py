"""Chargement centralisé et mis en cache des artefacts du dashboard.

Toutes les fonctions publiques (``load_*``) sont décorées avec
``st.cache_resource`` (objets Python vivants : modèles, scalers) ou
``st.cache_data`` (données sérialisables : DataFrame, dict JSON), pour ne
lire le disque qu'une seule fois par session Streamlit.

Gestion des erreurs
--------------------
Un artefact manquant (checkpoint non entraîné, échantillon de démo non
généré, ...) est une situation attendue en cours de développement — pas une
exception à laisser remonter en stacktrace brut dans le navigateur. Chaque
fonction publique intercepte l'échec, affiche un message ``st.error`` clair
avec l'instruction de remédiation, puis appelle ``st.stop()`` pour arrêter
proprement l'exécution de la page.

``check_all_loaded()`` a un rôle différent : c'est une sonde de statut
silencieuse (pas d'``st.error``/``st.stop``) utilisée par la sidebar pour
afficher un ✓/✗ par composant. Elle réutilise la logique de lecture brute
(fonctions ``_read_*``), pas les fonctions publiques ci-dessus, précisément
pour éviter qu'une simple vérification de statut dans la sidebar ne déclenche
un ``st.stop()`` qui figerait la page entière.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

_ROOT = Path(__file__).resolve().parent
while not (_ROOT / "pyproject.toml").exists() and _ROOT.parent != _ROOT:
    _ROOT = _ROOT.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.preprocessing import FeatureScaler
from src.models.isolation_forest import IsolationForestModel
from src.models.lstm_ae import LSTMAutoencoder
from src.models.vae import VAE

ROOT = _ROOT
DEVICE = torch.device("cpu")   # pas de GPU supposé disponible en démo

_CHECKPOINTS: dict[str, Path] = {
    "iforest": ROOT / "checkpoints" / "iforest" / "model.joblib",
    "vae": ROOT / "checkpoints" / "vae" / "model.pth",
    "lstm_ae": ROOT / "checkpoints" / "lstm_ae" / "model.pth",
}
_SCALER_PATHS: dict[str, Path] = {
    "iforest": ROOT / "checkpoints" / "iforest" / "scaler.pkl",
    "vae": ROOT / "checkpoints" / "vae" / "scaler.pkl",
    "lstm_ae": ROOT / "checkpoints" / "lstm_ae" / "scaler.pkl",
}
_DEMO_DATA_PATH = ROOT / "data" / "demo" / "kaggle_demo.parquet"
_THRESHOLDS_PATH = ROOT / "reports" / "tables" / "thresholds_final.json"
_FINAL_COMPARISON_PATH = ROOT / "reports" / "tables" / "final_comparison.csv"
_ROC_PR_CURVES_PATH = ROOT / "reports" / "tables" / "roc_pr_curves.json"


# ---------------------------------------------------------------------------
# Lecture brute — aucun appel Streamlit, lève une exception si l'artefact
# est absent ou corrompu. Partagée entre les loaders publics et
# check_all_loaded().
# ---------------------------------------------------------------------------


def _read_iforest(path: Path) -> IsolationForestModel:
    if not path.exists():
        raise FileNotFoundError(str(path))
    return IsolationForestModel.load(path)


def _read_vae(path: Path) -> VAE:
    if not path.exists():
        raise FileNotFoundError(str(path))
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model = VAE(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model


def _read_lstm_ae(path: Path) -> LSTMAutoencoder:
    if not path.exists():
        raise FileNotFoundError(str(path))
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model = LSTMAutoencoder(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model


def _read_scalers() -> dict[str, FeatureScaler]:
    scalers: dict[str, FeatureScaler] = {}
    for name, path in _SCALER_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(str(path))
        scalers[name] = FeatureScaler.load(path)
    return scalers


def _read_demo_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(str(path))
    return pd.read_parquet(path)


def _read_thresholds(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(str(path))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_final_comparison(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(str(path))
    return pd.read_csv(path)


def _read_roc_pr_curves(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(str(path))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _show_load_error(component: str, path: Path, exc: Exception, hint: str) -> None:
    """Affiche un message d'erreur clair (pas de stacktrace brut) et arrête la page."""
    try:
        shown_path = path.relative_to(ROOT)
    except ValueError:
        shown_path = path
    st.error(
        f"**{component}** n'a pas pu être chargé.\n\n"
        f"Fichier attendu : `{shown_path}`\n\n"
        f"Cause : {exc}\n\n"
        f"👉 {hint}",
        icon="🚨",
    )


# ---------------------------------------------------------------------------
# 1-3. Modèles
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Chargement d'Isolation Forest…")
def load_iforest() -> IsolationForestModel:
    """Charge `checkpoints/iforest/model.joblib` (mis en cache par session)."""
    path = _CHECKPOINTS["iforest"]
    try:
        return _read_iforest(path)
    except Exception as exc:
        _show_load_error(
            "Isolation Forest", path, exc,
            "Lancez `make train-all` d'abord pour entraîner et sauvegarder les modèles.",
        )
        st.stop()


@st.cache_resource(show_spinner="Chargement du VAE…")
def load_vae() -> VAE:
    """Charge `checkpoints/vae/model.pth`, en mode eval(), sur CPU."""
    path = _CHECKPOINTS["vae"]
    try:
        return _read_vae(path)
    except Exception as exc:
        _show_load_error(
            "VAE", path, exc,
            "Lancez `make train-all` d'abord pour entraîner et sauvegarder les modèles.",
        )
        st.stop()


@st.cache_resource(show_spinner="Chargement du LSTM-AE…")
def load_lstm_ae() -> LSTMAutoencoder:
    """Charge `checkpoints/lstm_ae/model.pth`, en mode eval(), sur CPU."""
    path = _CHECKPOINTS["lstm_ae"]
    try:
        return _read_lstm_ae(path)
    except Exception as exc:
        _show_load_error(
            "LSTM-AE", path, exc,
            "Lancez `make train-all` d'abord pour entraîner et sauvegarder les modèles.",
        )
        st.stop()


# ---------------------------------------------------------------------------
# 4. Scalers
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Chargement des scalers…")
def load_scalers() -> dict[str, FeatureScaler]:
    """Charge les 3 scalers (`checkpoints/{model}/scaler.pkl`)."""
    try:
        return _read_scalers()
    except Exception as exc:
        _show_load_error(
            "Scalers", ROOT / "checkpoints", exc,
            "Lancez `make train-all` d'abord pour entraîner et sauvegarder les modèles.",
        )
        st.stop()


# ---------------------------------------------------------------------------
# 5. Données de démo
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Chargement de l'échantillon de démo…")
def load_demo_data() -> pd.DataFrame:
    """Charge l'échantillon de démo `data/demo/kaggle_demo.parquet` (Prompt 15)."""
    try:
        return _read_demo_data(_DEMO_DATA_PATH)
    except Exception as exc:
        _show_load_error(
            "Échantillon de démo", _DEMO_DATA_PATH, exc,
            "Générez l'échantillon de démo (Prompt 15) avant de continuer.",
        )
        st.stop()


# ---------------------------------------------------------------------------
# 6. Seuils de décision (Phase 3)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Chargement des seuils de décision…")
def load_thresholds() -> dict:
    """Charge `reports/tables/thresholds_final.json` (seuils cost-optimaux, Phase 3)."""
    try:
        return _read_thresholds(_THRESHOLDS_PATH)
    except Exception as exc:
        _show_load_error(
            "Seuils de décision", _THRESHOLDS_PATH, exc,
            "Lancez le notebook 12 (analyse de seuil) pour générer ce fichier, "
            "ou `make train-all` s'il n'a pas encore été exécuté.",
        )
        st.stop()


# ---------------------------------------------------------------------------
# 6bis. Comparaison finale des modèles (Phase 3)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Chargement de la comparaison finale…")
def load_final_comparison() -> pd.DataFrame:
    """Charge `reports/tables/final_comparison.csv` — vue condensée des 3 modèles.

    Une ligne par modèle (Isolation Forest, VAE sur Kaggle CCF ; LSTM-AE sur
    PaySim), agrégée depuis `comparison_kaggle.json` (notebook 13) et
    `lstm_ae_evaluation.json` (notebook 14). La colonne ``dataset`` rappelle
    que les 3 modèles ne sont **pas** évalués sur la même population — une
    lecture de la Vue d'ensemble doit rester prudente sur ce point (voir
    `docs/05_results/section_lstm_paysim.md`, §5.4.1).
    """
    try:
        return _read_final_comparison(_FINAL_COMPARISON_PATH)
    except Exception as exc:
        _show_load_error(
            "Comparaison finale des modèles", _FINAL_COMPARISON_PATH, exc,
            "Générez `reports/tables/final_comparison.csv` (agrégation Phase 3) "
            "avant de continuer.",
        )
        st.stop()


@st.cache_data(show_spinner="Chargement des courbes ROC/PR…")
def load_roc_pr_curves() -> dict:
    """Charge `reports/tables/roc_pr_curves.json` — courbes ROC/PR précalculées.

    Un jeu de points ``(fpr, tpr, thresholds)`` et ``(precision, recall,
    thresholds)`` par modèle (``IsolationForest``, ``VAE`` sur Kaggle CCF ;
    ``LSTM-AE`` sur PaySim), sous-échantillonné à 200 points par courbe.
    Régénéré à l'identique de la méthodologie des notebooks 12/13 (IForest :
    scores bruts ; VAE : `reconstruction_probability`, MC n_samples=10) et
    14 (LSTM-AE : `sequence_score`, MSE moyenne masquée), pour que les AUC
    résultantes concordent avec `comparison_kaggle.json` /
    `lstm_ae_evaluation.json` — ni notebook 12/13 ni 14 n'avait persisté les
    points de courbe eux-mêmes (seuls les résumés scalaires l'ont été).
    """
    try:
        return _read_roc_pr_curves(_ROC_PR_CURVES_PATH)
    except Exception as exc:
        _show_load_error(
            "Courbes ROC/PR", _ROC_PR_CURVES_PATH, exc,
            "Régénérez `reports/tables/roc_pr_curves.json` à partir des "
            "checkpoints et des jeux de test (Kaggle CCF, PaySim) avant de continuer.",
        )
        st.stop()


# ---------------------------------------------------------------------------
# 7. Statut agrégé — pour la sidebar (✓/✗ par composant)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=5, show_spinner=False)
def check_all_loaded() -> dict[str, bool]:
    """Vérifie que chaque artefact se charge sans erreur, sans effet de bord UI.

    À la différence des fonctions ``load_*`` ci-dessus, cette fonction ne
    déclenche jamais ``st.error``/``st.stop`` : elle capture chaque échec en
    silence et retourne un simple booléen par composant, pour que la
    sidebar (voir `src/dashboard/utils/sidebar.py`) puisse afficher un
    indicateur ✓/✗ sans interrompre le rendu de la page en cours.

    Elle relit systématiquement le disque (pas de partage de cache avec les
    fonctions ``load_*``, qui ont un comportement d'échec différent —
    ``st.stop()``) mais reste bon marché grâce à un TTL de 5 s
    (``st.cache_data``) : un rerun de sidebar ne redéclenche pas de
    désérialisation à chaque interaction utilisateur, tout en repérant un
    nouveau checkpoint apparu (ex. entraînement lancé en tâche de fond) en
    quelques secondes, sans nécessiter de relancer le dashboard.

    Returns:
        Dict ``{nom_composant: bool}`` — ``True`` si l'artefact se charge
        correctement, ``False`` sinon.

    Example:
        >>> status = check_all_loaded()
        >>> status["VAE"]
        True
    """
    probes = {
        "Isolation Forest": lambda: _read_iforest(_CHECKPOINTS["iforest"]),
        "VAE": lambda: _read_vae(_CHECKPOINTS["vae"]),
        "LSTM-AE": lambda: _read_lstm_ae(_CHECKPOINTS["lstm_ae"]),
        "Scalers": _read_scalers,
        "Demo Data": lambda: _read_demo_data(_DEMO_DATA_PATH),
        "Thresholds": lambda: _read_thresholds(_THRESHOLDS_PATH),
        "Final Comparison": lambda: _read_final_comparison(_FINAL_COMPARISON_PATH),
        "ROC/PR Curves": lambda: _read_roc_pr_curves(_ROC_PR_CURVES_PATH),
    }
    status: dict[str, bool] = {}
    for name, probe in probes.items():
        try:
            probe()
            status[name] = True
        except Exception:
            status[name] = False
    return status
