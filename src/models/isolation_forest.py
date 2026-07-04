"""Wrapper Isolation Forest pour la détection d'anomalies.

Encapsule sklearn.ensemble.IsolationForest avec les conventions du projet.

Convention de score (critique pour l'évaluation Phase 03)
----------------------------------------------------------
sklearn.IsolationForest expose deux fonctions de score dont les signes
sont **inverses** et qu'il est facile de confondre :

* ``score_samples(X)``   : **plus grand = plus normal** (sortie brute, ≈ [-1, 0])
* ``decision_function(X)``: idem décalé par ``offset_`` (> 0 → normal, < 0 → anomalie)

Ce wrapper adopte la convention projet : **plus grand = plus anormal**, normalisé
dans [0, 1] :

    s(x) = clip((-score_samples(x) − min_train) / (max_train − min_train), 0, 1)

où ``min_train`` et ``max_train`` sont les bornes de ``-score_samples`` calculées
**sur les données d'entraînement** lors du ``fit``.  Les échantillons test plus
anormaux que tout ce qui a été vu à l'entraînement sont clippés à 1.0.

Référence théorique : docs/02_models/02_iforest_theory.md
"""

from __future__ import annotations

from pathlib import Path
from typing import Self

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from src.models.base import AnomalyDetector
from src.utils.setup import get_logger

_logger = get_logger(__name__)


class IsolationForestModel(AnomalyDetector):
    """Détecteur d'anomalies basé sur Isolation Forest.

    Encapsule ``sklearn.ensemble.IsolationForest`` en exposant un score
    d'anomalie dans [0, 1] (1 = très anormal) cohérent avec les autres
    modèles du projet (VAE, LSTM-AE).

    Note:
        Le sens du score est **inversé** par rapport à ``decision_function``
        et ``score_samples`` de sklearn.  Voir le module-docstring pour la
        convention complète.

    Args:
        n_estimators: Nombre d'iTrees dans la forêt (100 par défaut).
        max_samples: Taille du sous-échantillon ψ par arbre.  ``"auto"``
            utilise ``min(256, n_samples)``.
        contamination: Proportion attendue d'anomalies dans les données.
            ``"auto"`` règle le seuil interne sklearn à −0.5.
        max_features: Nombre de features à tirer par arbre (entier absolu
            ou flottant en fraction de ``n_features``).
        random_state: Graine pour la reproductibilité.

    Example:
        >>> model = IsolationForestModel(n_estimators=100, contamination="auto")
        >>> model.fit(X_train_normal)
        IsolationForestModel(n_estimators=100, ...)
        >>> scores = model.anomaly_score(X_test)   # [0, 1], 1 = anomalie
        >>> labels = model.predict(X_test, threshold=0.5)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: int | str = 256,
        contamination: float | str = "auto",
        max_features: int | float = 1.0,
        random_state: int = 42,
    ) -> None:
        self._clf = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
            max_features=max_features,
            random_state=random_state,
        )
        # Bornes calculées sur le train lors du fit — servent à la normalisation.
        self._score_min: float | None = None
        self._score_max: float | None = None

    # ------------------------------------------------------------------
    # AnomalyDetector interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Identifiant court du modèle.

        Returns:
            ``"isolation_forest"``
        """
        return "isolation_forest"

    @property
    def sklearn_model(self) -> IsolationForest:
        """Estimateur ``sklearn.ensemble.IsolationForest`` sous-jacent.

        Accès direct à l'objet interne, nécessaire pour les outils qui
        opèrent sur l'API sklearn brute (ex. ``shap.TreeExplainer``, qui
        parcourt la structure des arbres et ne connaît pas la convention de
        score inversée/normalisée de ce wrapper).

        Returns:
            L'instance ``IsolationForest`` entraînée (ou non) encapsulée.

        Example:
            >>> import shap
            >>> explainer = shap.TreeExplainer(model.sklearn_model)
        """
        return self._clf

    def fit(self, X: np.ndarray) -> Self:
        """Entraîne la forêt sur les données normales.

        Aucun label n'est utilisé — l'entraînement est entièrement non
        supervisé.  Après le fit, les bornes de normalisation
        ``_score_min`` / ``_score_max`` sont mémorisées pour convertir
        ``-score_samples`` en [0, 1] lors des appels à :meth:`score`.

        Args:
            X: Matrice de features de forme ``(n_samples, n_features)``.
               Doit contenir **uniquement des transactions normales**
               (one-class learning).

        Returns:
            self — permet le chaînage ``model.fit(X).predict(X_test)``.

        Example:
            >>> model.fit(X_train_normal)
            IsolationForestModel(n_estimators=100, ...)
        """
        _logger.info(
            "IsolationForestModel.fit — %d samples × %d features",
            X.shape[0], X.shape[1],
        )
        self._clf.fit(X)

        # Calculer les bornes sur les données d'entraînement.
        # score_samples : grand = normal → on inverse pour obtenir grand = anormal.
        raw_train = -self._clf.score_samples(X)
        self._score_min = float(raw_train.min())
        self._score_max = float(raw_train.max())
        _logger.debug(
            "Score range on train : [%.4f, %.4f] (before normalisation)",
            self._score_min, self._score_max,
        )
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Calcule le score d'anomalie normalisé dans [0, 1].

        Convention projet : **1 = très anormal, 0 = très normal**.
        C'est l'inverse de ``score_samples`` et ``decision_function`` de
        sklearn (où un score plus grand signifie plus normal).

        Formule :
            s(x) = clip((-score_samples(x) − min_train) / (max_train − min_train), 0, 1)

        Les samples test dont le score brut dépasse ``max_train``
        (plus anormaux que tout ce vu à l'entraînement) sont clippés à 1.0.

        Args:
            X: Matrice de features de forme ``(n_samples, n_features)``.

        Returns:
            Tableau 1-D ``float64`` de forme ``(n_samples,)`` avec des
            valeurs dans [0, 1].  ``score > threshold`` → prédit fraude.

        Raises:
            RuntimeError: Si :meth:`fit` n'a pas encore été appelé.

        Example:
            >>> scores = model.score(X_test)
            >>> assert scores.min() >= 0.0 and scores.max() <= 1.0
        """
        self._check_fitted()
        raw = -self._clf.score_samples(X)
        span = self._score_max - self._score_min  # type: ignore[operator]
        if span < 1e-10:
            return np.zeros(len(X), dtype=np.float64)
        s = (raw - self._score_min) / span
        return np.clip(s, 0.0, 1.0).astype(np.float64)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Alias de :meth:`score` — score d'anomalie dans [0, 1].

        Fourni pour cohérence avec la terminologie du rapport (Phase 03)
        et pour éviter toute confusion avec ``decision_function`` de
        sklearn dont le sens est opposé.

        Args:
            X: Matrice de features de forme ``(n_samples, n_features)``.

        Returns:
            Tableau 1-D ``float64`` de forme ``(n_samples,)``,
            identique à ``self.score(X)``.

        Example:
            >>> s = model.anomaly_score(X_test)
            >>> assert np.allclose(s, model.score(X_test))
        """
        return self.score(X)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Prédit les labels binaires fraude / normal.

        Seuillage de :meth:`score` : ``score(x) > threshold`` → fraude (1).

        Args:
            X: Matrice de features de forme ``(n_samples, n_features)``.
            threshold: Seuil de décision τ ∈ [0, 1].  La valeur par défaut
                (0.5) est un point de départ ; le seuil optimal doit être
                calibré sur le split de validation en Phase 03.

        Returns:
            Tableau ``np.int32`` de forme ``(n_samples,)`` avec des valeurs
            dans {0, 1} (1 = prédit fraude).

        Example:
            >>> labels = model.predict(X_test, threshold=0.5)
            >>> assert set(np.unique(labels)).issubset({0, 1})
        """
        return (self.score(X) > threshold).astype(np.int32)

    # ------------------------------------------------------------------
    # Persistance
    # ------------------------------------------------------------------

    def save(self, path: Path | str) -> None:
        """Sérialise le modèle entraîné avec joblib.

        Sauvegarde l'instance complète (forêt sklearn + bornes de
        normalisation) dans un fichier ``.pkl``.  Les répertoires parents
        sont créés si nécessaire.

        Args:
            path: Chemin de destination (ex. ``checkpoints/iforest/model.pkl``).

        Raises:
            RuntimeError: Si le modèle n'a pas encore été entraîné.

        Example:
            >>> model.save(Path("checkpoints/iforest/model.pkl"))
        """
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        _logger.info("IsolationForestModel saved → %s", path)

    @classmethod
    def load(cls, path: Path | str) -> "IsolationForestModel":
        """Charge un modèle précédemment sauvegardé.

        Args:
            path: Fichier écrit par :meth:`save`.

        Returns:
            Instance ``IsolationForestModel`` déjà entraînée.

        Raises:
            FileNotFoundError: Si *path* n'existe pas.

        Example:
            >>> model = IsolationForestModel.load("checkpoints/iforest/model.pkl")
            >>> scores = model.anomaly_score(X_test)
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Isolation Forest model file not found: {path}"
            )
        obj = joblib.load(path)
        _logger.info("IsolationForestModel loaded ← %s", path)
        return obj

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Vérifie que fit() a bien été appelé.

        Raises:
            RuntimeError: Si ``_score_min`` est None (fit non exécuté).
        """
        if self._score_min is None:
            raise RuntimeError(
                "IsolationForestModel.fit() must be called before score() / predict(). "
                "Train the model on normal data first."
            )

    def __repr__(self) -> str:
        fitted = self._score_min is not None
        clf = self._clf
        return (
            f"IsolationForestModel("
            f"n_estimators={clf.n_estimators}, "
            f"max_samples={clf.max_samples!r}, "
            f"contamination={clf.contamination!r}, "
            f"max_features={clf.max_features}, "
            f"fitted={fitted})"
        )
