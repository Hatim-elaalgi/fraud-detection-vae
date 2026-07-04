"""Comparaison statistique entre modèles de détection d'anomalie.

Ce module fournit des outils de comparaison post-hoc entre deux modèles
partageant le même jeu de test.  Deux approches complémentaires sont
proposées :

*   **Bootstrap percentile** pour l'estimation des intervalles de confiance
    et la comparaison des AUC-PR par test de permutation approximé.
*   **Analyse des désaccords** pour l'inspection des transactions sur
    lesquelles les deux modèles divergent le plus, outil essentiel pour
    comprendre les biais et les complémentarités entre architectures.

Convention de score : **score élevé = transaction plus suspecte**.

References:
    Efron, B. and Tibshirani, R.J. (1993).
    *An Introduction to the Bootstrap*. Chapman & Hall/CRC.

    Saito, T. and Rehmsmeier, M. (2015). The Precision-Recall Plot Is More
    Informative than the ROC Plot When Evaluating Binary Classifiers on
    Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432.
"""
from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _validate_inputs(
    y_true: np.ndarray,
    *score_arrays: np.ndarray,
    caller: str,
) -> tuple[np.ndarray, ...]:
    """Cast to numpy, verify shapes and binary constraint."""
    y = np.asarray(y_true, dtype=int)
    arrs = tuple(np.asarray(s, dtype=float) for s in score_arrays)
    for arr in arrs:
        if arr.shape != y.shape:
            raise ValueError(
                f"{caller}: all arrays must share the same shape; "
                f"y_true={y.shape} but a scores array has shape {arr.shape}."
            )
    unique = np.unique(y)
    if not set(unique.tolist()).issubset({0, 1}):
        raise ValueError(
            f"{caller}: y_true must contain only 0 and 1; "
            f"got {unique.tolist()}."
        )
    return (y, *arrs)


def _compute_auc(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric: Literal["roc", "pr"],
) -> float:
    """Return AUC; silently returns NaN on degenerate samples."""
    try:
        if metric == "roc":
            return float(roc_auc_score(y_true, scores))
        return float(average_precision_score(y_true, scores))
    except Exception:
        return float("nan")


def _percentile_ci(
    values: np.ndarray,
    ci: float,
) -> tuple[float, float]:
    """Symmetric percentile confidence interval from a bootstrap distribution."""
    alpha = (1.0 - ci) / 2.0
    low = float(np.nanpercentile(values, 100.0 * alpha))
    high = float(np.nanpercentile(values, 100.0 * (1.0 - alpha)))
    return low, high


# ---------------------------------------------------------------------------
# 1. bootstrap_auc_ci
# ---------------------------------------------------------------------------


def bootstrap_auc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric: Literal["roc", "pr"] = "pr",
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Percentile bootstrap confidence interval for AUC-ROC or AUC-PR.

    Resamples the test set with replacement ``n_bootstrap`` times and
    computes the chosen AUC metric on each resample.  The confidence
    interval is derived from the empirical percentiles of the bootstrap
    distribution (percentile method).

    Degenerate resamples — those containing only one class — are silently
    skipped.  A ``RuntimeWarning`` is raised if fewer than 100 valid
    resamples remain.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores (higher = more suspicious).
        metric: ``"pr"`` for AUC-PR (recommended for imbalanced datasets),
            ``"roc"`` for AUC-ROC.  Defaults to ``"pr"``.
        n_bootstrap: Number of bootstrap resamples.  Defaults to ``1000``.
        ci: Desired confidence level (e.g. ``0.95`` for a 95 % CI).
        seed: Random seed for reproducibility.  Defaults to ``42``.

    Returns:
        A three-element tuple ``(observed, lower, upper)`` where:

        - ``observed`` is the AUC on the full test set;
        - ``lower`` and ``upper`` are the percentile CI bounds.

    Raises:
        ValueError: If ``y_true`` contains fewer than two distinct classes,
            or if ``y_true`` and ``scores`` have incompatible shapes.

    Example:
        >>> obs, lo, hi = bootstrap_auc_ci(y_test, scores, metric="pr")
        >>> print(f"AUC-PR = {obs:.4f}  [{lo:.4f}, {hi:.4f}]")
    """
    y_true, scores = _validate_inputs(y_true, scores, caller="bootstrap_auc_ci")

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "bootstrap_auc_ci: y_true must contain at least one positive "
            "and one negative sample."
        )

    observed = _compute_auc(y_true, scores, metric)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_values: list[float] = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        v = _compute_auc(y_b, scores[idx], metric)
        if not np.isnan(v):
            boot_values.append(v)

    n_valid = len(boot_values)
    if n_valid < 100:
        warnings.warn(
            f"bootstrap_auc_ci: only {n_valid}/{n_bootstrap} valid resamples "
            "(rest were single-class); CI may be unreliable.",
            RuntimeWarning,
            stacklevel=2,
        )

    arr = np.asarray(boot_values)
    lower, upper = _percentile_ci(arr, ci)
    return observed, lower, upper


# ---------------------------------------------------------------------------
# 2. compare_models_bootstrap
# ---------------------------------------------------------------------------


def compare_models_bootstrap(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    model_a_name: str,
    model_b_name: str,
    n_bootstrap: int = 1000,
    metric: Literal["roc", "pr"] = "pr",
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """Paired bootstrap comparison of two models on AUC-PR (or AUC-ROC).

    Uses **paired** resampling: both models are evaluated on the same
    bootstrap indices at each iteration, correctly accounting for the
    correlation induced by shared test samples.

    In addition to individual confidence intervals, the function builds the
    bootstrap distribution of the **difference** AUC_A − AUC_B and derives
    an empirical one-sided p-value::

        p = proportion of bootstrap differences ≤ 0,

    testing H₀ : AUC_A ≤ AUC_B (model A is not better than B).  A small
    p-value (< 0.05) provides evidence that model A outperforms model B.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores_a: Anomaly scores from model A.
        scores_b: Anomaly scores from model B.
        model_a_name: Human-readable name for model A (used as dict key).
        model_b_name: Human-readable name for model B (used as dict key).
        n_bootstrap: Number of paired bootstrap resamples.
            Defaults to ``1000``.
        metric: AUC metric.  ``"pr"`` (default) or ``"roc"``.
        ci: Confidence level for the interval bounds.  Defaults to ``0.95``.
        seed: Random seed.  Defaults to ``42``.

    Returns:
        A dict with the following keys:

        ``model_a_name`` / ``model_b_name``
            Sub-dicts each with ``observed``, ``ci_low``, ``ci_high``.

        ``"difference"``
            Sub-dict with ``observed`` (AUC_A − AUC_B on the full test set),
            ``ci_low``, ``ci_high``, and ``bootstrap_values``
            (``np.ndarray`` of per-resample differences, useful for plotting
            the null distribution).

        ``"p_value"``
            Empirical one-sided p-value (proportion of bootstrap differences ≤ 0).

        ``"n_valid_bootstrap"``
            Number of resamples that contained both classes.

        ``"metric"``
            The AUC metric used (``"pr"`` or ``"roc"``).

        ``"ci"``
            The confidence level used.

    Example:
        >>> result = compare_models_bootstrap(
        ...     y_test, scores_if, scores_vae,
        ...     "IsolationForest", "VAE",
        ... )
        >>> print(result["difference"]["observed"], result["p_value"])
    """
    y_true, scores_a, scores_b = _validate_inputs(
        y_true, scores_a, scores_b, caller="compare_models_bootstrap"
    )

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "compare_models_bootstrap: y_true must contain at least one "
            "positive and one negative sample."
        )

    obs_a = _compute_auc(y_true, scores_a, metric)
    obs_b = _compute_auc(y_true, scores_b, metric)
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_a: list[float] = []
    boot_b: list[float] = []
    boot_diff: list[float] = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        va = _compute_auc(y_b, scores_a[idx], metric)
        vb = _compute_auc(y_b, scores_b[idx], metric)
        if np.isnan(va) or np.isnan(vb):
            continue
        boot_a.append(va)
        boot_b.append(vb)
        boot_diff.append(va - vb)

    arr_a = np.asarray(boot_a)
    arr_b = np.asarray(boot_b)
    arr_diff = np.asarray(boot_diff)

    if len(arr_diff) < 100:
        warnings.warn(
            f"compare_models_bootstrap: only {len(arr_diff)}/{n_bootstrap} "
            "valid paired resamples; results may be unreliable.",
            RuntimeWarning,
            stacklevel=2,
        )

    ci_a_low, ci_a_high = _percentile_ci(arr_a, ci)
    ci_b_low, ci_b_high = _percentile_ci(arr_b, ci)
    ci_diff_low, ci_diff_high = _percentile_ci(arr_diff, ci)

    p_value = float(np.mean(arr_diff <= 0.0)) if len(arr_diff) > 0 else float("nan")

    return {
        model_a_name: {
            "observed": obs_a,
            "ci_low": ci_a_low,
            "ci_high": ci_a_high,
        },
        model_b_name: {
            "observed": obs_b,
            "ci_low": ci_b_low,
            "ci_high": ci_b_high,
        },
        "difference": {
            "observed": obs_diff,
            "ci_low": ci_diff_low,
            "ci_high": ci_diff_high,
            "bootstrap_values": arr_diff,
        },
        "p_value": p_value,
        "n_valid_bootstrap": len(arr_diff),
        "metric": metric,
        "ci": ci,
    }


# ---------------------------------------------------------------------------
# 3. agreement_matrix
# ---------------------------------------------------------------------------


def agreement_matrix(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    threshold_a: float,
    threshold_b: float,
) -> pd.DataFrame:
    """Cross-tabulation of binary decisions from two models.

    Classifies each test sample into one of four mutually exclusive
    categories based on whether each model's score exceeds its respective
    decision threshold.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores_a: Anomaly scores from model A.
        scores_b: Anomaly scores from model B.
        threshold_a: Decision threshold for model A.  Samples with
            ``scores_a > threshold_a`` are predicted positive.
        threshold_b: Decision threshold for model B.

    Returns:
        ``pd.DataFrame`` with four rows (one per agreement category) and
        columns:

        ================  ===================================================
        n                 Total count of samples in this category.
        n_fraud           Number of true frauds (``y_true == 1``).
        n_legit           Number of legitimate transactions (``y_true == 0``).
        fraud_rate        ``n_fraud / n`` (0.0 when ``n == 0``).
        pct_of_total      Fraction of the full test set in this category.
        ================  ===================================================

        Index labels:

        * ``"Accord positif (A=1, B=1)"``
        * ``"Accord négatif (A=0, B=0)"``
        * ``"Désaccord A-seul (A=1, B=0)"``
        * ``"Désaccord B-seul (A=0, B=1)"``

    Example:
        >>> mat = agreement_matrix(y_test, scores_if, scores_vae, 0.63, 155.6)
        >>> print(mat[["n", "n_fraud", "fraud_rate"]])
    """
    y_true, scores_a, scores_b = _validate_inputs(
        y_true, scores_a, scores_b, caller="agreement_matrix"
    )

    pred_a = scores_a > threshold_a
    pred_b = scores_b > threshold_b
    fraud = y_true == 1

    categories: dict[str, np.ndarray] = {
        "Accord positif (A=1, B=1)": pred_a & pred_b,
        "Accord négatif (A=0, B=0)": ~pred_a & ~pred_b,
        "Désaccord A-seul (A=1, B=0)": pred_a & ~pred_b,
        "Désaccord B-seul (A=0, B=1)": ~pred_a & pred_b,
    }

    n_total = len(y_true)
    rows = []
    for mask in categories.values():
        n = int(mask.sum())
        n_fr = int((mask & fraud).sum())
        rows.append(
            {
                "n": n,
                "n_fraud": n_fr,
                "n_legit": n - n_fr,
                "fraud_rate": round(n_fr / n, 6) if n > 0 else 0.0,
                "pct_of_total": round(n / n_total, 6) if n_total > 0 else 0.0,
            }
        )

    return pd.DataFrame(
        rows,
        index=pd.Index(list(categories.keys()), name="agreement"),
    )


# ---------------------------------------------------------------------------
# 4. extract_disagreement_cases
# ---------------------------------------------------------------------------


def extract_disagreement_cases(
    df: pd.DataFrame,
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    threshold_a: float,
    threshold_b: float,
    n: int = 10,
) -> pd.DataFrame:
    """Return the n transactions where the two models disagree the most.

    Disagreement is quantified by the **absolute difference in percentile
    rank** between the two score arrays::

        gap_i = |rank_a(i) / N − rank_b(i) / N|

    Rank normalization ensures comparability between models whose raw scores
    live on different scales (e.g. IForest scores ∈ [0, 1] versus VAE
    reconstruction errors ∈ [0, +∞)).

    Args:
        df: Original feature DataFrame, shape ``(n_samples, n_features)``.
            Its positional order must match ``y_true`` and the score arrays.
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores_a: Anomaly scores from model A.
        scores_b: Anomaly scores from model B.
        threshold_a: Decision threshold for model A.
        threshold_b: Decision threshold for model B.
        n: Number of top disagreement cases to return.  Defaults to ``10``.

    Returns:
        ``pd.DataFrame`` of shape ``(n, n_features + 9)`` containing the
        original feature columns plus:

        =================  ====================================================
        y_true             Ground-truth label.
        score_a            Raw anomaly score from model A.
        score_b            Raw anomaly score from model B.
        rank_a             Percentile rank of ``score_a`` in (0, 1].
        rank_b             Percentile rank of ``score_b`` in (0, 1].
        pred_a             Binary prediction from model A (0 or 1).
        pred_b             Binary prediction from model B (0 or 1).
        score_gap          \|rank_a − rank_b\| — disagreement magnitude.
        binary_disagree    True when ``pred_a ≠ pred_b``.
        =================  ====================================================

        Rows are sorted by ``score_gap`` in descending order with a
        reset integer index.

    Raises:
        ValueError: If ``df``, ``y_true``, and scores do not all have the
            same number of rows.

    Example:
        >>> cases = extract_disagreement_cases(
        ...     df_test, y_test, scores_if, scores_vae,
        ...     threshold_if, threshold_vae, n=20,
        ... )
        >>> # Frauds flagged by VAE but missed by IForest
        >>> cases[cases["binary_disagree"] & (cases["y_true"] == 1)]
    """
    y_true, scores_a, scores_b = _validate_inputs(
        y_true, scores_a, scores_b, caller="extract_disagreement_cases"
    )
    if len(df) != len(y_true):
        raise ValueError(
            f"extract_disagreement_cases: df has {len(df)} rows but "
            f"y_true has {len(y_true)} elements."
        )

    n_total = len(y_true)
    rank_a = rankdata(scores_a, method="average") / n_total
    rank_b = rankdata(scores_b, method="average") / n_total

    score_gap = np.abs(rank_a - rank_b)
    pred_a = (scores_a > threshold_a).astype(int)
    pred_b = (scores_b > threshold_b).astype(int)

    top_idx = np.argsort(score_gap)[::-1][:n]

    result = df.reset_index(drop=True).iloc[top_idx].copy()
    result["y_true"] = y_true[top_idx]
    result["score_a"] = scores_a[top_idx]
    result["score_b"] = scores_b[top_idx]
    result["rank_a"] = rank_a[top_idx].round(6)
    result["rank_b"] = rank_b[top_idx].round(6)
    result["pred_a"] = pred_a[top_idx]
    result["pred_b"] = pred_b[top_idx]
    result["score_gap"] = score_gap[top_idx].round(6)
    result["binary_disagree"] = pred_a[top_idx] != pred_b[top_idx]

    return result.reset_index(drop=True)
