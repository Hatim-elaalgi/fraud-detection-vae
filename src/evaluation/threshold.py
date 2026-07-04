"""Threshold selection strategies for anomaly-score-based fraud detectors.

All functions follow the project convention: **higher score = more suspicious**.

Three complementary optimisation criteria are provided:

* **F1-optimal** — maximises the harmonic mean of precision and recall.
  Use when false positives and false negatives have roughly symmetric cost.

* **Youden's J** — maximises TPR − FPR (Youden 1950).  Common in medical
  and regulatory contexts; balanced between sensitivity and specificity.

* **Cost-optimal** — minimises ``c_FN × FN + c_FP × FP``.  Most
  operationally realistic for fraud: a missed fraud (FN) typically costs
  10–100× more than a false alarm (FP).

NaN handling
------------
All public functions silently exclude samples whose anomaly score is NaN
and emit a ``RuntimeWarning`` with the count removed.  This lets callers
pass raw model outputs (e.g. VAE reconstruction probability) without
pre-filtering.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _clean(
    y_true: np.ndarray,
    scores: np.ndarray,
    caller: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate inputs and drop NaN scores with a RuntimeWarning.

    Args:
        y_true: Ground-truth binary labels.
        scores: Continuous anomaly scores (may contain NaN).
        caller: Name of the public function to include in the warning message.

    Returns:
        ``(y_true_clean, scores_clean)`` with NaN rows removed.

    Raises:
        ValueError: If fewer than 2 samples remain after NaN removal, or if
            *y_true* contains values other than 0 and 1.
    """
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if y_true.shape != scores.shape:
        raise ValueError(
            f"{caller}: y_true and scores must have the same shape; "
            f"got {y_true.shape} vs {scores.shape}."
        )

    nan_mask = np.isnan(scores)
    if nan_mask.any():
        n_removed = int(nan_mask.sum())
        warnings.warn(
            f"{caller}: {n_removed} NaN score(s) excluded from computation "
            f"({n_removed / len(scores):.1%} of samples).",
            RuntimeWarning,
            stacklevel=3,
        )
        y_true = y_true[~nan_mask]
        scores = scores[~nan_mask]

    if len(scores) < 2:
        raise ValueError(
            f"{caller}: at least 2 non-NaN samples required; "
            f"only {len(scores)} remain."
        )

    return y_true, scores


def _confusion_at(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute confusion-matrix entries and derived rates at *threshold*."""
    y_pred = scores > threshold
    tp = int((y_pred & (y_true == 1)).sum())
    fp = int((y_pred & (y_true == 0)).sum())
    tn = int((~y_pred & (y_true == 0)).sum())
    fn = int((~y_pred & (y_true == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "nb_TP":     tp,
        "nb_FP":     fp,
        "nb_TN":     tn,
        "nb_FN":     fn,
    }


# ---------------------------------------------------------------------------
# 1. threshold_sweep
# ---------------------------------------------------------------------------


def threshold_sweep(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_thresholds: int = 200,
) -> pd.DataFrame:
    """Sweep decision threshold τ across the full score range and compute metrics.

    The sweep spans ``[scores.min(), scores.max()]`` uniformly.  For scores
    already in ``[0, 1]`` (e.g. Isolation Forest) this equals the ``[0, 1]``
    range; for unbounded scores (e.g. VAE reconstruction probability) it
    adapts automatically.

    The computation is fully vectorised: a boolean prediction matrix of shape
    ``(n_thresholds, n_samples)`` is built in a single NumPy operation, so
    even 200 thresholds over 100 k samples takes < 1 s on CPU.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores (higher = more suspicious).
            NaN values are excluded with a ``RuntimeWarning``.
        n_thresholds: Number of evenly spaced thresholds to evaluate.
            Defaults to ``200``.

    Returns:
        ``pd.DataFrame`` with ``n_thresholds`` rows and columns:

        ========== =============================================================
        threshold  Decision boundary τ used at this row.
        precision  TP / (TP + FP), or 0 when no sample is predicted positive.
        recall     TP / (TP + FN), or 0 when there are no actual positives.
        f1         Harmonic mean of precision and recall.
        nb_TP      Number of true positives.
        nb_FP      Number of false positives.
        nb_TN      Number of true negatives.
        nb_FN      Number of false negatives.
        ========== =============================================================

    Example:
        >>> df = threshold_sweep(y_test, anomaly_scores)
        >>> best_row = df.loc[df["f1"].idxmax()]
        >>> print(best_row["threshold"], best_row["f1"])
    """
    y_true, scores = _clean(y_true, scores, "threshold_sweep")

    thresholds = np.linspace(scores.min(), scores.max(), n_thresholds)

    # Vectorised prediction matrix: (n_thresholds, n_samples)
    y_pred_mat = scores[np.newaxis, :] > thresholds[:, np.newaxis]  # bool

    y_pos = y_true == 1  # (n_samples,) bool
    y_neg = y_true == 0

    tp = (y_pred_mat &  y_pos).sum(axis=1).astype(float)
    fp = (y_pred_mat &  y_neg).sum(axis=1).astype(float)
    tn = (~y_pred_mat & y_neg).sum(axis=1).astype(float)
    fn = (~y_pred_mat & y_pos).sum(axis=1).astype(float)

    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall    = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)

    return pd.DataFrame(
        {
            "threshold": thresholds,
            "precision": precision,
            "recall":    recall,
            "f1":        f1,
            "nb_TP":     tp.astype(int),
            "nb_FP":     fp.astype(int),
            "nb_TN":     tn.astype(int),
            "nb_FN":     fn.astype(int),
        }
    )


# ---------------------------------------------------------------------------
# 2. find_optimal_threshold_f1
# ---------------------------------------------------------------------------


def find_optimal_threshold_f1(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_thresholds: int = 200,
) -> tuple[float, float]:
    """Return the threshold that maximises the F1 score.

    Internally calls :func:`threshold_sweep` and selects the row with the
    highest ``f1`` value.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores.  NaN values are excluded.
        n_thresholds: Sweep resolution passed to :func:`threshold_sweep`.

    Returns:
        ``(threshold_opt, f1_max)`` — the optimal decision boundary and
        the F1 score achieved at that boundary.

    Example:
        >>> tau, f1 = find_optimal_threshold_f1(y_test, scores)
        >>> labels = (scores > tau).astype(int)
    """
    sweep = threshold_sweep(y_true, scores, n_thresholds=n_thresholds)
    best_idx = int(sweep["f1"].idxmax())
    row = sweep.iloc[best_idx]
    return float(row["threshold"]), float(row["f1"])


# ---------------------------------------------------------------------------
# 3. find_optimal_threshold_youden
# ---------------------------------------------------------------------------


def find_optimal_threshold_youden(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float]:
    """Return the threshold that maximises Youden's J statistic (TPR − FPR).

    Uses ``sklearn.metrics.roc_curve`` for an exact, efficient computation
    over all distinct score values (not limited to a fixed grid).

    Youden's J = TPR − FPR = Sensitivity + Specificity − 1.  A value of 0
    indicates no better than chance; 1 indicates perfect discrimination.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores.  NaN values are excluded.

    Returns:
        ``(threshold_opt, youden_j)`` — the optimal decision boundary and
        the Youden's J value (TPR − FPR) at that boundary.

    Raises:
        ValueError: If *y_true* contains only one class after NaN removal
            (``roc_curve`` is undefined in that case).

    Example:
        >>> tau, j = find_optimal_threshold_youden(y_test, scores)
    """
    y_true, scores = _clean(y_true, scores, "find_optimal_threshold_youden")

    if len(np.unique(y_true)) < 2:
        raise ValueError(
            "find_optimal_threshold_youden: y_true must contain both classes "
            "(0 and 1) to compute the ROC curve."
        )

    fprs, tprs, thresholds = roc_curve(y_true, scores, drop_intermediate=True)
    j = tprs - fprs
    # roc_curve prepends a sentinel threshold (max_score + 1); include it so
    # argmax indexing aligns correctly with the returned thresholds array.
    best_idx = int(np.argmax(j))
    return float(thresholds[best_idx]), float(j[best_idx])


# ---------------------------------------------------------------------------
# 4. find_optimal_threshold_cost
# ---------------------------------------------------------------------------


def find_optimal_threshold_cost(
    y_true: np.ndarray,
    scores: np.ndarray,
    cost_fn: float,
    cost_fp: float,
    n_thresholds: int = 200,
) -> tuple[float, float]:
    """Return the threshold that minimises the operational cost.

    Total cost at threshold τ:

        ``C(τ) = cost_fn × FN(τ) + cost_fp × FP(τ)``

    In typical fraud detection ``cost_fn ≫ cost_fp`` (a missed fraud is
    far more expensive than a false alarm), so this method tends to select
    a lower threshold than the F1-optimal one, capturing more fraud at the
    expense of more false alarms.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores.  NaN values are excluded.
        cost_fn: Cost of one missed fraud (false negative).  Must be ≥ 0.
        cost_fp: Cost of one false alarm (false positive).  Must be ≥ 0.
        n_thresholds: Sweep resolution.  Defaults to ``200``.

    Returns:
        ``(threshold_opt, min_cost)`` — the threshold that minimises total
        cost and the corresponding minimum cost.

    Raises:
        ValueError: If *cost_fn* or *cost_fp* is negative.

    Example:
        >>> tau, cost = find_optimal_threshold_cost(
        ...     y_test, scores, cost_fn=500, cost_fp=1
        ... )
    """
    if cost_fn < 0 or cost_fp < 0:
        raise ValueError(
            f"cost_fn and cost_fp must be non-negative; "
            f"got cost_fn={cost_fn}, cost_fp={cost_fp}."
        )

    sweep = threshold_sweep(y_true, scores, n_thresholds=n_thresholds)
    total_cost = cost_fn * sweep["nb_FN"] + cost_fp * sweep["nb_FP"]
    best_idx = int(total_cost.idxmin())
    return float(sweep.loc[best_idx, "threshold"]), float(total_cost.iloc[best_idx])


# ---------------------------------------------------------------------------
# 5. CostMatrix
# ---------------------------------------------------------------------------


@dataclass
class CostMatrix:
    """Asymmetric misclassification cost for fraud detection.

    In practice, letting a fraud go undetected (false negative) is far more
    costly than flagging a legitimate transaction for manual review (false
    positive).  This dataclass captures both costs and exposes a convenience
    method for computing total operational cost at a given threshold.

    Attributes:
        cost_fn: Cost incurred per missed fraud (false negative).
            Represents the average financial loss from an undetected fraud.
        cost_fp: Cost incurred per false alarm (false positive).
            Represents the operational cost of manually reviewing a legitimate
            transaction flagged as suspicious.

    Example:
        >>> cm = CostMatrix(cost_fn=500.0, cost_fp=2.0)
        >>> cm.total_cost(nb_fn=10, nb_fp=300)
        5600.0
    """

    cost_fn: float
    cost_fp: float

    def __post_init__(self) -> None:
        if self.cost_fn < 0 or self.cost_fp < 0:
            raise ValueError(
                f"CostMatrix: cost_fn and cost_fp must be non-negative; "
                f"got cost_fn={self.cost_fn}, cost_fp={self.cost_fp}."
            )

    def total_cost(self, nb_fn: int | float, nb_fp: int | float) -> float:
        """Compute the total operational cost for given error counts.

        Args:
            nb_fn: Number of false negatives (missed frauds).
            nb_fp: Number of false positives (false alarms).

        Returns:
            ``cost_fn × nb_fn + cost_fp × nb_fp`` as a float.

        Example:
            >>> CostMatrix(cost_fn=100.0, cost_fp=1.0).total_cost(5, 200)
            700.0
        """
        return float(self.cost_fn * nb_fn + self.cost_fp * nb_fp)


# ---------------------------------------------------------------------------
# 6. summarize_thresholds
# ---------------------------------------------------------------------------


def summarize_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
    cost_fn: float,
    cost_fp: float,
    n_thresholds: int = 200,
) -> pd.DataFrame:
    """Comparative table of the three threshold-selection strategies.

    Runs all three optimisation methods (F1, Youden, cost) and evaluates
    each optimal threshold on the full confusion matrix.  The result is a
    three-row ``pd.DataFrame`` ready for display or CSV export.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores.  NaN values are excluded once
            and the cleaned arrays are reused across all methods.
        cost_fn: Cost per missed fraud (false negative), passed to
            :func:`find_optimal_threshold_cost` and used to compute
            ``total_cost`` for the F1 and Youden rows as well.
        cost_fp: Cost per false alarm (false positive).
        n_thresholds: Sweep resolution shared by F1 and cost methods.

    Returns:
        ``pd.DataFrame`` with index ``["F1", "Youden", "Cost"]`` and columns:

        ============== ======================================================
        threshold      Optimal decision boundary τ.
        precision      Precision at that threshold.
        recall         Recall (TPR) at that threshold.
        f1             F1 score at that threshold.
        nb_TP          True positives.
        nb_FP          False positives.
        nb_TN          True negatives.
        nb_FN          False negatives.
        total_cost     ``cost_fn × nb_FN + cost_fp × nb_FP``.
        youden_j       TPR − FPR at that threshold.
        ============== ======================================================

    Example:
        >>> df = summarize_thresholds(y_test, scores, cost_fn=500, cost_fp=1)
        >>> print(df[["threshold", "f1", "total_cost"]])
    """
    # Clean once — reuse for all three methods to ensure consistency.
    y_true, scores = _clean(y_true, scores, "summarize_thresholds")
    cm_helper = CostMatrix(cost_fn=cost_fn, cost_fp=cost_fp)

    tau_f1,  _  = find_optimal_threshold_f1(y_true, scores, n_thresholds)
    tau_cost, _ = find_optimal_threshold_cost(y_true, scores, cost_fn, cost_fp, n_thresholds)

    # Youden may raise if only one class — degrade gracefully.
    try:
        tau_youden, _ = find_optimal_threshold_youden(y_true, scores)
    except ValueError as exc:
        warnings.warn(
            f"summarize_thresholds: Youden threshold unavailable — {exc}  "
            "Using F1-optimal threshold as fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        tau_youden = tau_f1

    rows = []
    for method, tau in [("F1", tau_f1), ("Youden", tau_youden), ("Cost", tau_cost)]:
        cf = _confusion_at(y_true, scores, tau)
        tpr = cf["recall"]                        # = TPR
        fpr = (
            cf["nb_FP"] / (cf["nb_FP"] + cf["nb_TN"])
            if (cf["nb_FP"] + cf["nb_TN"]) > 0
            else 0.0
        )
        rows.append(
            {
                "method":     method,
                "threshold":  tau,
                **cf,
                "total_cost": cm_helper.total_cost(cf["nb_FN"], cf["nb_FP"]),
                "youden_j":   round(tpr - fpr, 6),
            }
        )

    df = pd.DataFrame(rows).set_index("method")
    # Reorder columns for readability
    ordered = [
        "threshold", "precision", "recall", "f1",
        "nb_TP", "nb_FP", "nb_TN", "nb_FN",
        "total_cost", "youden_j",
    ]
    return df[ordered]
