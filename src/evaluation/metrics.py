"""Evaluation metrics for anomaly-based fraud detection.

All scalar functions accept:
    y_true  : array-like of int, shape (n_samples,) — ground-truth labels (0/1).
    y_score : array-like of float, shape (n_samples,) — anomaly scores
              (higher = more suspicious).

Plotting functions return a ``matplotlib.axes.Axes`` and never call
``plt.show()``, so callers control display and save behaviour.
"""
from __future__ import annotations

import time
import warnings
from typing import Literal, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_k(k: Union[int, float], n: int) -> int:
    """Convert *k* to an absolute count.

    Args:
        k: Absolute integer count, or a float in ``(0, 1)`` interpreted as a
           fraction of *n*.
        n: Total number of samples.

    Returns:
        Integer count clamped to ``[1, n]``.

    Raises:
        ValueError: If *k* is a float outside ``(0, 1)``, or a non-positive int.
    """
    if isinstance(k, float):
        if not 0.0 < k < 1.0:
            raise ValueError(
                f"When k is a float it must be in (0, 1); got {k!r}."
            )
        k_abs = max(1, round(k * n))
    else:
        k_abs = int(k)
        if k_abs <= 0:
            raise ValueError(f"k must be positive; got {k!r}.")
    return min(k_abs, n)


def _check_has_positives(y_true: np.ndarray, fn_name: str) -> bool:
    """Return True when y_true has at least one positive; warn and return False otherwise."""
    if int(y_true.sum()) == 0:
        warnings.warn(
            f"{fn_name}: y_true contains no positive samples — returning NaN.",
            RuntimeWarning,
            stacklevel=3,
        )
        return False
    return True


def _check_two_classes(y_true: np.ndarray, fn_name: str) -> bool:
    """Return True when y_true contains both classes; warn and return False otherwise."""
    if len(np.unique(y_true)) < 2:
        warnings.warn(
            f"{fn_name}: y_true contains only one class — returning NaN.",
            RuntimeWarning,
            stacklevel=3,
        )
        return False
    return True


# ---------------------------------------------------------------------------
# AUC wrappers (with random-baseline documentation)
# ---------------------------------------------------------------------------


def compute_auc_roc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve — sklearn wrapper.

    **Random baseline: 0.5.**  A random scorer that assigns scores
    independently of the label achieves AUC-ROC = 0.5 in expectation.
    Values below 0.5 indicate a scorer that is *worse* than chance.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores (higher = more suspicious),
            shape ``(n_samples,)``.

    Returns:
        AUC-ROC in ``[0, 1]``, or ``float('nan')`` when *y_true* has only
        one class; a ``RuntimeWarning`` is emitted in that case.

    Example:
        >>> compute_auc_roc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))
        0.75
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    if not _check_two_classes(y_true, "compute_auc_roc"):
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def compute_auc_pr(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under the Precision-Recall curve (average precision) — sklearn wrapper.

    **Random baseline: prevalence = y_true.mean().**  A random scorer
    achieves AUPRC ≈ the fraction of positive examples in the dataset.
    For a 0.1 % fraud rate the random baseline is ≈ 0.001, making AUPRC
    far more informative than AUC-ROC under severe class imbalance.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores (higher = more suspicious),
            shape ``(n_samples,)``.

    Returns:
        AUPRC in ``[0, 1]``, or ``float('nan')`` when *y_true* has only
        one class; a ``RuntimeWarning`` is emitted in that case.

    Example:
        >>> compute_auc_pr(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))
        0.8333...
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    if not _check_two_classes(y_true, "compute_auc_pr"):
        return float("nan")
    return float(average_precision_score(y_true, scores))


# ---------------------------------------------------------------------------
# Legacy AUC aliases (kept for backward compatibility)
# ---------------------------------------------------------------------------


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the ROC curve (AUC-ROC).

    Returns ``nan`` when *y_true* contains only one class (metric undefined).

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_score: Continuous anomaly scores, shape ``(n_samples,)``.

    Returns:
        AUC-ROC in ``[0, 1]``, or ``float('nan')`` for single-class input.

    Example:
        >>> roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))
        0.75
    """
    return compute_auc_roc(y_true, y_score)


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the Precision-Recall curve (AUPRC / average precision).

    More informative than AUC-ROC under severe class imbalance (e.g. 0.17 %
    fraud rate in Kaggle CCF), because it focuses on the minority class.

    Returns ``nan`` when *y_true* contains only one class.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_score: Continuous anomaly scores, shape ``(n_samples,)``.

    Returns:
        AUPRC in ``[0, 1]``, or ``float('nan')`` for single-class input.

    Example:
        >>> pr_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))
        0.8333...
    """
    return compute_auc_pr(y_true, y_score)


# ---------------------------------------------------------------------------
# Threshold-based metrics
# ---------------------------------------------------------------------------


def precision_at_threshold(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> float:
    """Precision when labelling every sample with ``score > threshold`` as fraud.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores, shape ``(n_samples,)``.
        threshold: Decision boundary.  Samples with ``score > threshold``
            are predicted as fraud (1).

    Returns:
        Precision in ``[0, 1]``, or ``0.0`` when no sample exceeds the
        threshold (zero predicted positives).

    Example:
        >>> precision_at_threshold(
        ...     np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]), 0.5
        ... )
        1.0
    """
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(scores, dtype=float) > threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall_at_threshold(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> float:
    """Recall when labelling every sample with ``score > threshold`` as fraud.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores, shape ``(n_samples,)``.
        threshold: Decision boundary.

    Returns:
        Recall in ``[0, 1]``, or ``0.0`` when *y_true* has no positives;
        a ``RuntimeWarning`` is emitted in that case.

    Example:
        >>> recall_at_threshold(
        ...     np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]), 0.5
        ... )
        1.0
    """
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(scores, dtype=float) > threshold).astype(int)
    if not _check_has_positives(y_true, "recall_at_threshold"):
        return 0.0
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    return tp / int(y_true.sum())


def f1_at_threshold(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> float:
    """F1 score when labelling every sample with ``score > threshold`` as fraud.

    Computed as the harmonic mean of ``precision_at_threshold`` and
    ``recall_at_threshold`` at the same *threshold*.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores, shape ``(n_samples,)``.
        threshold: Decision boundary.  Samples with ``score > threshold``
            are predicted as fraud (1).

    Returns:
        F1 in ``[0, 1]``, or ``0.0`` when both precision and recall are zero.

    Example:
        >>> f1_at_threshold(
        ...     np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]), 0.5
        ... )
        1.0
    """
    p = precision_at_threshold(y_true, scores, threshold)
    r = recall_at_threshold(y_true, scores, threshold)
    return 2 * p * r / (p + r) if (p + r) > 0.0 else 0.0


# ---------------------------------------------------------------------------
# Top-k metrics (k as absolute count OR fraction of total volume)
# ---------------------------------------------------------------------------


def precision_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: Union[int, float],
) -> float:
    """Precision among the top-*k* highest-scoring samples.

    Answers: "of the k alerts sent to an analyst, how many are real fraud?"
    Typical operational value: ``k=100`` (daily analyst capacity).

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_score: Continuous anomaly scores, shape ``(n_samples,)``.
        k: Number of top-scoring samples to inspect.  Two forms are accepted:

            - **Absolute** ``int``: e.g. ``k=100`` selects the 100 highest scores.
            - **Fraction** ``float`` in ``(0, 1)``: e.g. ``k=0.01`` selects the
              top 1 % of samples.  Converted to ``round(k * n_samples)``.

            Clamped to ``len(y_true)`` if the resolved value exceeds dataset size.

    Returns:
        Precision@k in ``[0, 1]``.

    Example:
        >>> precision_at_k(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]), k=2)
        1.0
        >>> precision_at_k(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]), k=0.5)
        1.0
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    k_abs = _resolve_k(k, len(y_true))
    top_k_idx = np.argsort(y_score)[::-1][:k_abs]
    return float(y_true[top_k_idx].mean())


def recall_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: Union[int, float],
) -> float:
    """Proportion of all frauds captured in the top-*k* highest-scoring samples.

    Answers: "of all actual frauds, how many appear in the k alerts?"

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_score: Continuous anomaly scores, shape ``(n_samples,)``.
        k: Number of top-scoring samples to inspect.  Two forms are accepted:

            - **Absolute** ``int``: e.g. ``k=100`` selects the 100 highest scores.
            - **Fraction** ``float`` in ``(0, 1)``: e.g. ``k=0.01`` selects the
              top 1 % of samples.  Converted to ``round(k * n_samples)``.

            Clamped to ``len(y_true)`` if the resolved value exceeds dataset size.

    Returns:
        Recall@k in ``[0, 1]``, or ``0.0`` when *y_true* has no positives;
        a ``RuntimeWarning`` is emitted in that case.

    Example:
        >>> recall_at_k(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]), k=2)
        1.0
        >>> recall_at_k(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]), k=0.5)
        1.0
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    if not _check_has_positives(y_true, "recall_at_k"):
        return 0.0
    k_abs = _resolve_k(k, len(y_true))
    top_k_idx = np.argsort(y_score)[::-1][:k_abs]
    return float(y_true[top_k_idx].sum() / y_true.sum())


# ---------------------------------------------------------------------------
# Threshold search
# ---------------------------------------------------------------------------


def optimal_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric: Literal["f1", "precision", "recall", "youden"] = "f1",
) -> tuple[float, float]:
    """Find the decision threshold that maximises *metric*.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_score: Continuous anomaly scores, shape ``(n_samples,)``.
        metric: Criterion to maximise.  One of:

            - ``"f1"``       — harmonic mean of precision and recall.
            - ``"precision"``— maximise precision (fewest false alarms).
            - ``"recall"``   — maximise recall (fewest missed frauds).
            - ``"youden"``   — Youden's J = TPR − FPR (balances both error types).

    Returns:
        ``(best_threshold, best_metric_value)`` as a 2-tuple of floats.

    Raises:
        ValueError: If *metric* is not one of the accepted values.

    Example:
        >>> thresh, f1 = optimal_threshold(y_true, y_score, metric="f1")
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)

    if metric == "youden":
        fprs, tprs, thresholds = roc_curve(y_true, y_score)
        j = tprs - fprs
        idx = int(np.argmax(j))
        return float(thresholds[idx]), float(j[idx])

    if metric not in ("f1", "precision", "recall"):
        raise ValueError(
            f"metric must be 'f1', 'precision', 'recall', or 'youden'; got {metric!r}"
        )

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
    # precision_recall_curve appends a sentinel (p=1, r=0) with no threshold.
    p, r, t = precisions[:-1], recalls[:-1], thresholds

    if len(t) == 0:
        return 0.0, 0.0

    if metric == "f1":
        denom = p + r
        with np.errstate(invalid="ignore", divide="ignore"):
            scores = np.where(denom > 0, 2 * p * r / denom, 0.0)
    elif metric == "precision":
        scores = p
    else:  # recall
        scores = r

    idx = int(np.argmax(scores))
    return float(t[idx]), float(scores[idx])


def confusion_matrix_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, int | float]:
    """Confusion matrix and derived rates at a fixed decision *threshold*.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_score: Continuous anomaly scores, shape ``(n_samples,)``.
        threshold: Samples with ``score > threshold`` are predicted fraud (1).

    Returns:
        Dict with integer keys ``TP``, ``FP``, ``TN``, ``FN`` and float
        keys ``precision``, ``recall``, ``f1``.  Rates are ``0.0`` when the
        denominator is zero (e.g. no predicted positives → precision = 0).

    Example:
        >>> cm = confusion_matrix_at_threshold(y_true, y_score, threshold=0.5)
        >>> cm["TP"] + cm["FN"] == y_true.sum()
        True
    """
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_score, dtype=float) > threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def full_evaluation_report(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k_values: list[int] | None = None,
) -> dict:
    """All evaluation metrics concatenated in a single nested dict.

    Computes the optimal F1 threshold on the fly and uses it for the
    confusion matrix block.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_score: Continuous anomaly scores, shape ``(n_samples,)``.
        k_values: List of k values for precision/recall@k.  Defaults to
            ``[50, 100, 500]``.

    Returns:
        Nested dict with the following top-level keys:

        - ``"roc_auc"``          — float
        - ``"pr_auc"``           — float
        - ``"precision_at_k"``   — ``{k: float}``
        - ``"recall_at_k"``      — ``{k: float}``
        - ``"optimal_threshold"``— ``{"threshold": float, "f1": float}``
        - ``"confusion_matrix"`` — ``{TP, FP, TN, FN, precision, recall, f1}``

    Example:
        >>> report = full_evaluation_report(y_true, y_score, k_values=[100])
        >>> 0.0 <= report["roc_auc"] <= 1.0
        True
    """
    if k_values is None:
        k_values = [50, 100, 500]

    best_thresh, best_f1 = optimal_threshold(y_true, y_score, metric="f1")
    cm = confusion_matrix_at_threshold(y_true, y_score, threshold=best_thresh)

    return {
        "roc_auc": compute_auc_roc(y_true, y_score),
        "pr_auc": compute_auc_pr(y_true, y_score),
        "precision_at_k": {k: precision_at_k(y_true, y_score, k) for k in k_values},
        "recall_at_k": {k: recall_at_k(y_true, y_score, k) for k in k_values},
        "optimal_threshold": {"threshold": best_thresh, "f1": best_f1},
        "confusion_matrix": cm,
    }


# ---------------------------------------------------------------------------
# Inference latency benchmark
# ---------------------------------------------------------------------------


def benchmark_inference_latency(
    model,
    X_sample,
    n_runs: int = 100,
) -> dict:
    """Measure per-transaction inference latency on CPU.

    Runs *model* on *X_sample* ``n_runs`` times with no gradient computation
    and returns mean and 95th-percentile latency **per transaction** in
    microseconds.  Forces CPU execution to reflect a realistic production
    context — most real-time fraud-detection services do not provision GPUs
    for low-latency inference.

    Args:
        model: Any callable accepting *X_sample*.  For ``torch.nn.Module``
            instances the method automatically moves the model to CPU, sets
            eval mode, and wraps each call in ``torch.no_grad()``.  For
            sklearn estimators, wrap the relevant method (e.g.
            ``lambda X: clf.decision_function(X)``) before passing.
        X_sample: Input array or tensor passed verbatim to *model*.
            ``len(X_sample)`` is used to normalise latency per transaction.
        n_runs: Number of timed repetitions.  Defaults to ``100``.  A warm-up
            run (not timed) is performed first to exclude JIT-compilation costs.

    Returns:
        Dict with keys:

        - ``"mean_us"``    — mean latency per transaction (µs).
        - ``"p95_us"``     — 95th-percentile latency per transaction (µs).
        - ``"total_runs"`` — number of timed repetitions executed.
        - ``"n_samples"``  — number of transactions per run (``len(X_sample)``).

    Example:
        >>> result = benchmark_inference_latency(model, X_val[:256], n_runs=200)
        >>> print(f"mean {result['mean_us']:.1f} µs  p95 {result['p95_us']:.1f} µs")
    """
    # --- torch-specific setup ------------------------------------------------
    _is_torch = False
    try:
        import torch
        import torch.nn as nn
        if isinstance(model, nn.Module):
            _is_torch = True
            model = model.cpu().eval()
            if isinstance(X_sample, torch.Tensor):
                X_sample = X_sample.cpu()
    except ImportError:
        pass

    n_samples = len(X_sample)

    def _call() -> None:
        if _is_torch:
            import torch
            with torch.no_grad():
                model(X_sample)
        else:
            model(X_sample)

    # warm-up (excluded from timing)
    _call()

    latencies_us: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _call()
        t1 = time.perf_counter()
        latencies_us.append((t1 - t0) * 1e6 / n_samples)

    arr = np.asarray(latencies_us)
    return {
        "mean_us": float(arr.mean()),
        "p95_us": float(np.percentile(arr, 95)),
        "total_runs": n_runs,
        "n_samples": n_samples,
    }


# ---------------------------------------------------------------------------
# Full metrics table (one row per model, ready to concatenate)
# ---------------------------------------------------------------------------


def compute_full_metrics_table(
    y_true: np.ndarray,
    scores: np.ndarray,
    model_name: str,
    k_values: list[int] | None = None,
) -> pd.DataFrame:
    """Evaluate all metrics and return a single-row ``pd.DataFrame``.

    Orchestrates ``compute_auc_roc``, ``compute_auc_pr``, ``precision_at_k``,
    ``recall_at_k``, and the optimal F1 threshold.  Each call produces one
    row; concatenate results across models with ``pd.concat`` to build a
    comparison table.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        scores: Continuous anomaly scores (higher = more suspicious),
            shape ``(n_samples,)``.
        model_name: Human-readable model identifier used as the ``DataFrame``
            index and the ``"model"`` column before indexing.
        k_values: Absolute k values for precision/recall@k.  Defaults to
            ``[10, 50, 100]``.  Float fractions (e.g. ``0.01``) are also
            accepted — see ``precision_at_k``.

    Returns:
        ``pd.DataFrame`` with one row (index = *model_name*) and columns::

            roc_auc | pr_auc | precision@10 | recall@10 | … | f1_opt | threshold_opt

    Example:
        >>> rows = [
        ...     compute_full_metrics_table(y_true, scores_lstm, "LSTM-AE", k_values=[10, 50, 100]),
        ...     compute_full_metrics_table(y_true, scores_iso,  "IsoForest"),
        ... ]
        >>> pd.concat(rows)
    """
    if k_values is None:
        k_values = [10, 50, 100]

    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)

    # Degenerate case: no positive samples — undefined metrics returned as NaN.
    if int(y_true.sum()) == 0:
        warnings.warn(
            "compute_full_metrics_table: y_true has no positive samples — "
            "AUC and threshold metrics will be NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        row: dict[str, object] = {"roc_auc": float("nan"), "pr_auc": float("nan")}
        for k in k_values:
            col_suffix = f"{k}" if isinstance(k, int) else f"{k:.0%}"
            row[f"precision@{col_suffix}"] = 0.0
            row[f"recall@{col_suffix}"] = 0.0
        row["f1_opt"] = float("nan")
        row["threshold_opt"] = float("nan")
        return pd.DataFrame([row], index=pd.Index([model_name], name="model"))

    row: dict[str, object] = {}
    row["roc_auc"] = compute_auc_roc(y_true, scores)
    row["pr_auc"] = compute_auc_pr(y_true, scores)

    for k in k_values:
        col_suffix = f"{k}" if isinstance(k, int) else f"{k:.0%}"
        row[f"precision@{col_suffix}"] = precision_at_k(y_true, scores, k)
        row[f"recall@{col_suffix}"] = recall_at_k(y_true, scores, k)

    best_thresh, best_f1 = optimal_threshold(y_true, scores, metric="f1")
    row["f1_opt"] = best_f1
    row["threshold_opt"] = best_thresh

    df = pd.DataFrame([row], index=pd.Index([model_name], name="model"))
    return df


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------


def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    ax: Axes | None = None,
    label: str | None = None,
    color: str | None = None,
) -> Axes:
    """Plot the ROC curve with AUC value embedded in the legend.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_score: Continuous anomaly scores, shape ``(n_samples,)``.
        ax: Existing ``Axes`` to draw on.  Creates a new figure if ``None``.
        label: Legend prefix.  Defaults to ``"ROC"``.
        color: Line colour passed directly to ``ax.plot``.

    Returns:
        The ``Axes`` containing the curve (for further customisation or saving).

    Example:
        >>> fig, ax = plt.subplots()
        >>> plot_roc_curve(y_true, y_score, ax=ax, label="VAE", color="steelblue")
        >>> fig.savefig("roc.png")
    """
    if ax is None:
        _, ax = plt.subplots()

    auc_val = compute_auc_roc(y_true, y_score)
    fprs, tprs, _ = roc_curve(y_true, y_score)

    legend_label = f"{label or 'ROC'} (AUC = {auc_val:.3f})"
    plot_kwargs: dict = {"label": legend_label, "linewidth": 1.8}
    if color is not None:
        plot_kwargs["color"] = color

    ax.plot(fprs, tprs, **plot_kwargs)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="_no_legend_")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    return ax


def plot_pr_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    ax: Axes | None = None,
    label: str | None = None,
    color: str | None = None,
) -> Axes:
    """Plot the Precision-Recall curve with AUPRC embedded in the legend.

    Preferred over ROC under class imbalance (e.g. 0.17 % fraud rate).

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_score: Continuous anomaly scores, shape ``(n_samples,)``.
        ax: Existing ``Axes`` to draw on.  Creates a new figure if ``None``.
        label: Legend prefix.  Defaults to ``"PR"``.
        color: Line colour passed directly to ``ax.plot``.

    Returns:
        The ``Axes`` containing the curve.

    Example:
        >>> plot_pr_curve(y_true, y_score, label="Isolation Forest", color="tomato")
    """
    if ax is None:
        _, ax = plt.subplots()

    auprc_val = compute_auc_pr(y_true, y_score)
    precisions, recalls, _ = precision_recall_curve(y_true, y_score)

    baseline = float(np.asarray(y_true).mean())
    legend_label = f"{label or 'PR'} (AUPRC = {auprc_val:.3f})"
    plot_kwargs: dict = {"label": legend_label, "linewidth": 1.8}
    if color is not None:
        plot_kwargs["color"] = color

    ax.plot(recalls, precisions, **plot_kwargs)
    ax.axhline(baseline, color="grey", linestyle="--", linewidth=0.8, label="_no_legend_")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="upper right")
    return ax


def plot_score_distribution(
    y_true: np.ndarray,
    y_score: np.ndarray,
    ax: Axes | None = None,
) -> Axes:
    """Overlapping histogram of anomaly scores split by class.

    Visualises how well the model separates fraud (1) from normal (0)
    transactions.  Greater separation → better calibration.

    Args:
        y_true: Ground-truth binary labels, shape ``(n_samples,)``.
        y_score: Continuous anomaly scores, shape ``(n_samples,)``.
        ax: Existing ``Axes`` to draw on.  Creates a new figure if ``None``.

    Returns:
        The ``Axes`` containing the two overlapping histograms.

    Example:
        >>> fig, ax = plt.subplots(figsize=(8, 4))
        >>> plot_score_distribution(y_true, y_score, ax=ax)
    """
    if ax is None:
        _, ax = plt.subplots()

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)

    scores_normal = y_score[y_true == 0]
    scores_fraud = y_score[y_true == 1]

    bins = min(50, max(10, len(y_score) // 20))

    ax.hist(
        scores_normal, bins=bins, alpha=0.55,
        label=f"Normal (n={len(scores_normal):,})", density=True,
    )
    ax.hist(
        scores_fraud, bins=bins, alpha=0.55,
        label=f"Fraud  (n={len(scores_fraud):,})", density=True,
    )
    ax.set_xlabel("Anomaly score")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution by Class")
    ax.legend()
    return ax
