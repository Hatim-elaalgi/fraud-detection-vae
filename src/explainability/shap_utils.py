"""Utilitaires SHAP communs à l'Isolation Forest et au VAE.

Ce module fournit un point d'entrée unique pour construire des explainers
SHAP adaptés à chacun des deux modèles à base de features tabulaires du
projet, et pour exploiter leurs résultats (top features contributives par
transaction).

Deux stratégies d'explication radicalement différentes sont utilisées, et il
est essentiel de ne pas les confondre :

* **Isolation Forest → ``shap.TreeExplainer`` (exact).** L'algorithme TreeSHAP
  (Lundberg et al., 2018) exploite la structure interne des arbres
  (``sklearn.ensemble.IsolationForest``) pour calculer les valeurs de Shapley
  **exactement**, en temps polynomial, sans aucune approximation ni
  échantillonnage. Les valeurs retournées vérifient l'additivité stricte :
  ``sum(shap_values) == score(x) - E[score]`` à l'erreur flottante près.

* **VAE → ``shap.KernelExplainer`` (approximatif).** Le VAE n'est pas un
  modèle à base d'arbres : ses prédictions ne sont accessibles qu'au travers
  d'une fonction boîte noire (:func:`vae_score_fn`). ``KernelExplainer``
  estime les valeurs de Shapley par une **régression pondérée sur des
  coalitions de features échantillonnées** (LIME pondéré par le noyau de
  Shapley), un processus intrinsèquement approximatif dont la variance
  diminue avec ``nsamples`` mais qui ne garantit jamais l'exactitude ni,
  contrairement à TreeSHAP, la stricte additivité.

Les deux explainers étant coûteux à construire (TreeExplainer parcourt toute
la forêt ; KernelExplainer évalue le modèle sur tout le fond de référence dès
l'instanciation), les fonctions ``build_*_explainer`` sont mémoïsées par
modèle via le décorateur :func:`_cache_by_model`.

References:
    Lundberg, S. M., et al. (2018). Consistent Individualized Feature
    Attribution for Tree Ensembles. arXiv:1802.03888.

    Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting
    Model Predictions. NeurIPS.
"""
from __future__ import annotations

import functools
import weakref
from typing import Callable, TypeVar

import numpy as np
import pandas as pd
import shap
import torch

from src.models.isolation_forest import IsolationForestModel
from src.models.vae import VAE

_Explainer = TypeVar("_Explainer")
_Model = TypeVar("_Model")


# ---------------------------------------------------------------------------
# Cache — les explainers sont coûteux à construire
# ---------------------------------------------------------------------------


def _cache_by_model(
    cache: "weakref.WeakKeyDictionary",
) -> Callable[[Callable[..., _Explainer]], Callable[..., _Explainer]]:
    """Fabrique un décorateur qui mémoïse un ``build_*_explainer`` par modèle.

    La clé de cache est l'instance du modèle passée en premier argument
    positionnel (``model``), stockée dans une ``WeakKeyDictionary`` : l'entrée
    de cache est automatiquement libérée quand le modèle est garbage-collecté,
    sans qu'il soit nécessaire de gérer une invalidation manuelle.

    Args:
        cache: Dictionnaire faible partagé entre tous les appels, un par
            fonction ``build_*_explainer`` (un ``TreeExplainer`` et un
            ``KernelExplainer`` construits pour le même modèle ne doivent
            évidemment pas partager la même entrée).

    Returns:
        Décorateur à appliquer à une fonction ``build_fn(model, ...)``.

    Example:
        >>> _CACHE = weakref.WeakKeyDictionary()
        >>> @_cache_by_model(_CACHE)
        ... def build_something(model): ...
    """

    def decorator(build_fn: Callable[..., _Explainer]) -> Callable[..., _Explainer]:
        @functools.wraps(build_fn)
        def wrapper(model: _Model, *args, **kwargs) -> _Explainer:
            cached = cache.get(model)
            if cached is not None:
                return cached
            explainer = build_fn(model, *args, **kwargs)
            cache[model] = explainer
            return explainer

        return wrapper

    return decorator


_IFOREST_EXPLAINER_CACHE: "weakref.WeakKeyDictionary[IsolationForestModel, shap.TreeExplainer]" = (
    weakref.WeakKeyDictionary()
)
_VAE_EXPLAINER_CACHE: "weakref.WeakKeyDictionary[VAE, shap.KernelExplainer]" = (
    weakref.WeakKeyDictionary()
)


# ---------------------------------------------------------------------------
# 1. Isolation Forest — TreeExplainer (exact)
# ---------------------------------------------------------------------------


@_cache_by_model(_IFOREST_EXPLAINER_CACHE)
def build_iforest_explainer(model: IsolationForestModel) -> shap.TreeExplainer:
    """Construit un ``TreeExplainer`` SHAP **exact** pour l'Isolation Forest.

    Enveloppe directement ``model.sklearn_model`` (l'estimateur
    ``sklearn.ensemble.IsolationForest`` interne) plutôt que le wrapper
    :class:`IsolationForestModel` : TreeSHAP a besoin d'introspecter la
    structure brute des arbres (seuils de split, feuilles, profondeurs), à
    laquelle seul l'objet sklearn donne accès.

    Important — convention de signe : pour ``IsolationForest``, SHAP explique
    en interne la longueur de chemin moyenne brute par arbre (``tree_output =
    "raw_value"``), une quantité où **une valeur élevée signifie « normal »**
    (chemin d'isolement long), exactement comme ``score_samples`` de sklearn —
    et donc à l'opposé de la convention du wrapper projet
    (``IsolationForestModel.score``, VAE, LSTM-AE : **élevé = anormal**).
    :func:`explain_instance` inverse le signe des valeurs SHAP et de la
    valeur de base avant de les retourner, précisément pour que le signe soit
    cohérent avec cette convention partagée (une contribution positive pousse
    toujours vers l'anomalie, quel que soit le modèle expliqué). Cette
    inversion est une transformation linéaire exacte de la quantité expliquée
    par TreeSHAP ; elle ne modifie ni son exactitude ni son additivité, mais
    ne garantit pas non plus l'égalité stricte avec ``model.score(x)`` — qui
    applique en plus une normalisation min-max non linéaire (voir
    ``src/models/isolation_forest.py``).

    Args:
        model: Instance :class:`IsolationForestModel` déjà entraînée
            (``model.fit(...)`` doit avoir été appelé).

    Returns:
        ``shap.TreeExplainer`` prêt à être passé à :func:`explain_instance`.
        Le résultat est mémoïsé par instance de *model* — les appels
        suivants avec le même modèle retournent l'explainer déjà construit
        sans reconstruction.

    Note:
        Exact et rapide : la complexité de TreeSHAP est polynomiale en la
        profondeur des arbres, indépendante du nombre de features évaluées
        simultanément — contrairement à l'approche par échantillonnage de
        :func:`build_vae_explainer`.

    Example:
        >>> explainer = build_iforest_explainer(iforest_model)
        >>> explanation = explain_instance(explainer, X_test[:5])
    """
    return shap.TreeExplainer(model.sklearn_model)


# ---------------------------------------------------------------------------
# 2. VAE — fonction de score scalaire pour SHAP
# ---------------------------------------------------------------------------


def vae_score_fn(model: VAE, x: np.ndarray) -> np.ndarray:
    """Score d'anomalie MSE du VAE, sous forme de fonction boîte noire numpy.

    C'est cette fonction — et non le modèle PyTorch brut ``model.forward``
    — qui doit être passée à SHAP : ``KernelExplainer`` perturbe des lots de
    features arbitraires (coalitions), potentiellement hors distribution, et
    a besoin d'une fonction ``np.ndarray -> np.ndarray`` scalaire par ligne,
    pas d'un ``nn.Module`` retournant un triplet ``(x_hat, mu, logvar)``.

    Le score utilisé est la **MSE de reconstruction déterministe** —
    reconstruction depuis la moyenne ``mu`` de l'encodeur, sans tirage de
    ``reparameterize`` — plutôt que la probabilité de reconstruction
    Monte-Carlo (:func:`src.models.vae.reconstruction_probability`). Ce choix
    est déterminant pour SHAP : ``KernelExplainer`` suppose une fonction
    stable d'un appel à l'autre pour le même ``x`` ; un score qui varie par
    tirage aléatoire (comme le ferait ``model.forward``, qui appelle
    ``reparameterize`` à chaque passage) ajouterait un bruit d'échantillonnage
    non désiré à l'estimation des valeurs de Shapley, en plus du bruit de
    l'échantillonnage de coalitions déjà inhérent à KernelExplainer.

    Args:
        model: VAE entraîné (instance de :class:`~src.models.vae.VAE`).
        x: Batch de features de forme ``(n_samples, input_dim)``, tableau
            numpy (c'est le format que produit ``KernelExplainer`` en
            interne lors de la perturbation des coalitions).

    Returns:
        Tableau 1-D ``float64`` de forme ``(n_samples,)`` — score élevé =
        plus anormal, cohérent avec la convention du projet.

    Example:
        >>> scores = vae_score_fn(vae_model, X_test[:10])
        >>> scores.shape
        (10,)
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        x_t = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        with torch.no_grad():
            mu, _logvar = model.encoder(x_t)
            x_hat = model.decoder(mu)  # reconstruction déterministe (pas de bruit z)
            score = ((x_t - x_hat) ** 2).sum(dim=1)
    finally:
        model.train(was_training)
    return score.cpu().numpy().astype(np.float64)


@_cache_by_model(_VAE_EXPLAINER_CACHE)
def build_vae_explainer(
    model: VAE,
    background: np.ndarray,
    n_background: int = 100,
) -> shap.KernelExplainer:
    """Construit un ``KernelExplainer`` SHAP **approximatif** pour le VAE.

    Le VAE n'étant pas un modèle à base d'arbres, ses valeurs de Shapley ne
    peuvent être calculées exactement : ``KernelExplainer`` les estime par
    régression pondérée sur des coalitions de features échantillonnées,
    autour d'un jeu de données de référence (« background ») représentant la
    distribution nominale. Le coût de ``KernelExplainer`` étant linéaire en
    la taille du background (le modèle y est évalué à l'initialisation pour
    calculer la valeur de référence ``expected_value``, puis ré-évalué à
    chaque coalition testée), *background* est sous-échantillonné à
    *n_background* lignes via ``shap.sample`` avant construction.

    Args:
        model: VAE entraîné, passé tel quel à :func:`vae_score_fn` via une
            fermeture (*closure*) plutôt que directement à
            ``KernelExplainer`` (qui n'accepte qu'une fonction, pas un
            ``nn.Module``).
        background: Jeu de données de référence représentant la distribution
            nominale, forme ``(n_background_total, input_dim)`` — typiquement
            un échantillon des transactions normales du train set.
        n_background: Taille du sous-échantillon de référence conservé.
            Défaut 100, compromis usuel entre stabilité de l'estimation et
            coût de calcul (chaque explication ré-évalue le modèle
            ``O(n_background × nsamples)`` fois). Si ``len(background) <=
            n_background``, aucun sous-échantillonnage n'est effectué.

    Returns:
        ``shap.KernelExplainer`` prêt à être passé à :func:`explain_instance`.
        Le résultat est mémoïsé par instance de *model* — les appels
        suivants avec le même modèle retournent l'explainer déjà construit
        (y compris si un *background* différent était fourni ; reconstruire
        l'explainer avec un autre fond de référence nécessite de vider
        explicitement le cache).

    Note:
        Approximatif : la variance des valeurs de Shapley estimées diminue
        avec *n_background* et avec ``nsamples`` (voir
        :func:`explain_instance`), mais l'exactitude de TreeSHAP
        (:func:`build_iforest_explainer`) n'est jamais atteinte.

    Example:
        >>> explainer = build_vae_explainer(vae_model, X_train_normal, n_background=100)
        >>> explanation = explain_instance(explainer, X_test[:1], nsamples=200)
    """
    background = np.asarray(background)
    background_sample = (
        shap.sample(background, n_background) if len(background) > n_background else background
    )
    return shap.KernelExplainer(lambda x: vae_score_fn(model, x), background_sample)


# ---------------------------------------------------------------------------
# 3. Explication d'instance(s) — API commune aux deux explainers
# ---------------------------------------------------------------------------


def explain_instance(
    explainer: shap.TreeExplainer | shap.KernelExplainer,
    X_instance: np.ndarray,
    nsamples: int = 200,
) -> shap.Explanation:
    """Calcule les valeurs de Shapley pour une ou plusieurs instances.

    Point d'entrée unique pour les deux types d'explainer du module : le
    comportement diffère selon le type reçu, mais l'appelant manipule dans
    les deux cas un ``shap.Explanation`` en retour.

    Args:
        explainer: Explainer construit par :func:`build_iforest_explainer`
            ou :func:`build_vae_explainer`.
        X_instance: Une ou plusieurs lignes à expliquer, forme
            ``(n_features,)`` ou ``(n_instances, n_features)``. Les vecteurs
            1-D sont promus en matrice à une seule ligne.
        nsamples: Nombre de coalitions de features échantillonnées par
            ``KernelExplainer`` pour estimer chaque valeur de Shapley — plus
            de coalitions réduisent la variance de l'estimation au prix d'un
            temps de calcul accru. **Ignoré pour ``TreeExplainer``**, qui
            calcule les valeurs exactement sans échantillonnage.

    Note:
        Pour ``TreeExplainer`` (Isolation Forest), les valeurs et la valeur
        de base sont retournées **signe inversé** par rapport à la sortie
        brute de SHAP, afin d'aligner leur convention (« élevé = anormal »)
        sur celle utilisée partout ailleurs dans le projet — voir la note de
        :func:`build_iforest_explainer`. Aucune inversion n'est nécessaire
        pour ``KernelExplainer`` : :func:`vae_score_fn` respecte déjà cette
        convention nativement.

    Returns:
        ``shap.Explanation`` avec ``.values`` de forme
        ``(n_instances, n_features)``, ``.base_values`` de forme
        ``(n_instances,)`` et ``.data`` = *X_instance*.

    Raises:
        TypeError: Si *explainer* n'est ni un ``TreeExplainer`` ni un
            ``KernelExplainer``.

    Example:
        >>> explanation = explain_instance(iforest_explainer, X_test[0])
        >>> explanation.values.shape
        (1, n_features)
        >>> explanation = explain_instance(vae_explainer, X_test[:3], nsamples=500)
    """
    X_instance = np.atleast_2d(np.asarray(X_instance))

    if isinstance(explainer, shap.TreeExplainer):
        # Exact — nsamples n'a pas de sens pour TreeSHAP, silencieusement ignoré.
        raw = explainer(X_instance)
        # SHAP explique en interne la longueur de chemin brute (élevé = normal,
        # convention sklearn) ; on inverse le signe pour retrouver la convention
        # projet (élevé = anormal), cf. docstring de build_iforest_explainer.
        return shap.Explanation(
            values=-np.asarray(raw.values),
            base_values=-np.asarray(raw.base_values),
            data=raw.data,
            feature_names=getattr(raw, "feature_names", None),
        )

    if isinstance(explainer, shap.KernelExplainer):
        values = np.asarray(
            explainer.shap_values(X_instance, nsamples=nsamples, silent=True)
        )
        base_values = np.full(len(X_instance), explainer.expected_value, dtype=np.float64)
        return shap.Explanation(values=values, base_values=base_values, data=X_instance)

    raise TypeError(
        f"explain_instance: explainer non supporté ({type(explainer).__name__}); "
        "attendu shap.TreeExplainer ou shap.KernelExplainer."
    )


# ---------------------------------------------------------------------------
# 4. Résumé des top features contributives
# ---------------------------------------------------------------------------


def top_features_from_shap(
    explanation: shap.Explanation,
    feature_names: list[str],
    k: int = 5,
) -> pd.DataFrame:
    """Retourne les *k* features à la plus forte contribution absolue.

    Si *explanation* couvre plusieurs instances, le classement se fait sur
    la moyenne des valeurs absolues par feature (magnitude de contribution
    typique), tandis que le signe rapporté est celui de la valeur moyenne
    signée — utile pour un résumé agrégé, mais à interpréter avec prudence
    si les instances tirent le score dans des directions opposées (des
    contributions de signe contraire peuvent s'annuler dans la moyenne).
    Pour une explication au sens strict d'une transaction individuelle,
    appeler cette fonction avec une ``Explanation`` à une seule instance.

    Args:
        explanation: Résultat de :func:`explain_instance`.
        feature_names: Noms des features, dans le même ordre que les
            colonnes utilisées pour construire l'explainer. Doit avoir la
            même longueur que le nombre de features de *explanation*.
        k: Nombre de features à retourner. Défaut 5.

    Returns:
        ``pd.DataFrame`` trié par contribution absolue décroissante, avec
        les colonnes :

        ================ ===========================================
        feature          Nom de la feature.
        shap_value       Valeur de Shapley (moyenne signée si plusieurs
                         instances).
        abs_shap_value   Valeur absolue — critère de tri.
        direction        ``"vers anomalie"`` si ``shap_value > 0``,
                         ``"vers normal"`` sinon.
        ================ ===========================================

    Raises:
        ValueError: Si ``len(feature_names)`` ne correspond pas au nombre de
            features de *explanation*, ou si *explanation* n'a ni 1 ni 2
            dimensions.

    Example:
        >>> explanation = explain_instance(explainer, X_test[0])
        >>> top_features_from_shap(explanation, feature_names, k=5)
                feature  shap_value  abs_shap_value       direction
        0       Amount        0.42            0.42   vers anomalie
        1           V14       -0.31            0.31     vers normal
        ...
    """
    values = np.asarray(explanation.values)

    if values.ndim == 2:
        mean_abs = np.abs(values).mean(axis=0)
        mean_signed = values.mean(axis=0)
    elif values.ndim == 1:
        mean_abs = np.abs(values)
        mean_signed = values
    else:
        raise ValueError(
            f"top_features_from_shap: explanation.values doit être 1-D ou 2-D, "
            f"forme reçue {values.shape}."
        )

    n_features = mean_abs.shape[0]
    if len(feature_names) != n_features:
        raise ValueError(
            f"top_features_from_shap: {len(feature_names)} feature_names fournis "
            f"mais explanation porte sur {n_features} features."
        )

    k = min(k, n_features)
    order = np.argsort(mean_abs)[::-1][:k]

    return pd.DataFrame(
        {
            "feature": [feature_names[i] for i in order],
            "shap_value": mean_signed[order],
            "abs_shap_value": mean_abs[order],
            "direction": [
                "vers anomalie" if v > 0 else "vers normal" for v in mean_signed[order]
            ],
        }
    ).reset_index(drop=True)
