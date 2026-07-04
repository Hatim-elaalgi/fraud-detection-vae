"""Feature engineering, scaling and preprocessing pipeline for fraud datasets.

Supports three datasets:
- **Kaggle CCF** (``dataset_name="ccf"``) — 31 columns, PCA features V1-V28.
- **PaySim** (``dataset_name="paysim"``) — 11 columns, semantic features.
- **IEEE-CIS** (``dataset_name="ieee_cis"``) — 434 columns, pass-through only.

Typical usage::

    config = PreprocessingConfig(
        dataset_name="ccf",
        model_target="vae",
        label_col="Class",
    )
    df_scaled = apply_preprocessing(df_raw, config)
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler

from src.utils.io import get_project_root
from src.utils.setup import get_logger

_logger = get_logger(__name__)

_PAYSIM_TYPE_CATEGORIES: list[str] = [
    "CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"
]

DatasetName = Literal["ccf", "paysim", "ieee_cis"]
ScalerType = Literal["standard", "robust", "quantile"]
ModelTarget = Literal["iforest", "vae", "lstm_ae"]


# ---------------------------------------------------------------------------
# 1. Feature engineering
# ---------------------------------------------------------------------------


def engineer_features(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Add domain-specific features for the specified dataset.

    Returns a copy — the original DataFrame is never modified.

    Kaggle CCF (``dataset_name`` contains ``"ccf"``):
        - ``Amount_log`` = ``np.log1p(Amount)`` — compresses the heavy tail.
        - ``Hour`` = ``(Time // 3600) % 24`` — hour of day (0-23).
        - ``Hour_sin``, ``Hour_cos`` — cyclical encoding so 23 h and 0 h are
          adjacent for neural networks.

    PaySim (``dataset_name`` contains ``"paysim"``):
        - ``balance_diff_orig`` = ``oldbalanceOrg - newbalanceOrig - amount``.
          Non-zero means the source balance was not updated correctly (fraud signal).
        - ``balance_diff_dest`` = ``newbalanceDest - oldbalanceDest - amount``.
          Non-zero means the destination balance was not updated correctly.
        - ``amount_log`` = ``np.log1p(amount)`` — compress the heavy tail.
        - ``amount_ratio_orig`` = ``amount / (oldbalanceOrg + 1)`` — fraction of
          the source balance transferred; near 1.0 is a strong fraud indicator.
        - ``balance_zero_orig`` — binary flag (int8): source account drained to
          zero while it was non-zero before the transaction.
        - ``step_sin``, ``step_cos`` — cyclical daily-cycle encoding
          (``step % 24`` gives hour-of-day in the simulation).
        - ``type`` is one-hot encoded into 5 columns ``type_CASH_IN``,
          ``type_CASH_OUT``, ``type_DEBIT``, ``type_PAYMENT``, ``type_TRANSFER``
          (``uint8``).  The original ``type`` column is dropped.  Missing
          categories are filled with 0, so the output always has exactly
          5 dummy columns.

    Args:
        df: Raw input DataFrame.
        dataset_name: One of ``"ccf"``, ``"paysim"``, or ``"ieee_cis"``.
            Matching is case-insensitive and ignores hyphens/underscores.

    Returns:
        A new DataFrame with added (CCF / PaySim) or unchanged (IEEE-CIS)
        features.

    Raises:
        KeyError: If *df* is missing a required column for the dataset.

    Example:
        >>> df_raw = pd.read_csv("data/raw/creditcard.csv")
        >>> df_eng = engineer_features(df_raw, dataset_name="ccf")
        >>> "Amount_log" in df_eng.columns
        True
    """
    df = df.copy()
    name = dataset_name.lower().replace("-", "_")

    if "ccf" in name or "kaggle" in name:
        df["Amount_log"] = np.log1p(df["Amount"])
        df["Hour"] = (df["Time"].astype(np.int64) // 3600) % 24
        # Cyclical encoding: 23 h and 0 h become adjacent for neural networks
        df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
        df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)

    elif "paysim" in name:
        df["balance_diff_orig"] = (
            df["oldbalanceOrg"] - df["newbalanceOrig"] - df["amount"]
        )
        df["balance_diff_dest"] = (
            df["newbalanceDest"] - df["oldbalanceDest"] - df["amount"]
        )
        df["amount_log"] = np.log1p(df["amount"])
        # Fraction of origin balance transferred (high ratio → suspicious)
        df["amount_ratio_orig"] = df["amount"] / (df["oldbalanceOrg"] + 1)
        # Binary flag: source account drained to zero (strong fraud signal)
        df["balance_zero_orig"] = (
            (df["newbalanceOrig"] == 0) & (df["oldbalanceOrg"] > 0)
        ).astype(np.int8)
        # Cyclical daily cycle (step % 24 = hour of day in simulation)
        df["step_sin"] = np.sin(2 * np.pi * (df["step"] % 24) / 24)
        df["step_cos"] = np.cos(2 * np.pi * (df["step"] % 24) / 24)

        dummies = pd.get_dummies(df["type"], prefix="type").astype(np.uint8)
        for cat in _PAYSIM_TYPE_CATEGORIES:
            col = f"type_{cat}"
            if col not in dummies.columns:
                dummies[col] = np.uint8(0)
        dummies = dummies[[f"type_{cat}" for cat in _PAYSIM_TYPE_CATEGORIES]]
        df = pd.concat([df.drop(columns=["type"]), dummies], axis=1)

    elif "ieee" in name:
        pass  # IEEE-CIS: no default engineering; caller handles V-column selection

    else:
        _logger.warning(
            "Unknown dataset_name %r — no feature engineering applied.", dataset_name
        )

    _logger.debug(
        "engineer_features: dataset=%r, shape=%s", dataset_name, df.shape
    )
    return df


# ---------------------------------------------------------------------------
# 2. FeatureScaler
# ---------------------------------------------------------------------------


class FeatureScaler:
    """Wrapper around sklearn scalers with column tracking and persistence.

    Encapsulates ``StandardScaler`` (Gaussian assumption, suited for VAE and
    LSTM-AE) or ``RobustScaler`` (robust to anomaly outliers, suited for
    Isolation Forest).  The fitted column list is stored so that
    :meth:`transform` always uses the exact columns seen during :meth:`fit`.

    Args:
        scaler_type: ``"standard"`` for ``StandardScaler`` (zero-mean,
            unit-variance) or ``"robust"`` for ``RobustScaler`` (median /
            IQR-based, less influenced by extreme fraud values).

    Raises:
        ValueError: If *scaler_type* is not ``"standard"`` or ``"robust"``.

    Example:
        >>> scaler = FeatureScaler(scaler_type="standard")
        >>> scaler.fit(df_train, columns=["V1", "V2", "Amount_log"])
        >>> X_scaled = scaler.transform(df_test)
    """

    def __init__(self, scaler_type: ScalerType = "standard") -> None:
        if scaler_type == "standard":
            self._scaler: StandardScaler | RobustScaler | QuantileTransformer = StandardScaler()
        elif scaler_type == "robust":
            self._scaler = RobustScaler()
        elif scaler_type == "quantile":
            # Maps each feature to N(0,1) via rank statistics — immune to outliers.
            # n_quantiles=1000 is sufficient for >10k training rows.
            self._scaler = QuantileTransformer(
                output_distribution="normal", n_quantiles=1000, random_state=42
            )
        else:
            raise ValueError(
                f"scaler_type must be 'standard', 'robust', or 'quantile'; got {scaler_type!r}"
            )
        self.scaler_type: ScalerType = scaler_type
        self._columns: list[str] | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def columns(self) -> list[str] | None:
        """Feature columns used during :meth:`fit`, or ``None`` if not yet fitted."""
        return self._columns

    def fit(self, df: pd.DataFrame, columns: list[str]) -> "FeatureScaler":
        """Fit the internal scaler on the specified *columns* of *df*.

        Args:
            df: DataFrame containing at least the *columns* listed.
            columns: Column names to include in scaling.

        Returns:
            self (for chaining).

        Example:
            >>> scaler.fit(df_normal, ["V1", "V2", "Amount_log"])
        """
        self._columns = list(columns)
        self._scaler.fit(df[self._columns])
        _logger.debug("FeatureScaler fitted on %d columns.", len(self._columns))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Scale *df* using the parameters learnt during :meth:`fit`.

        Args:
            df: DataFrame with the same columns used during :meth:`fit`.

        Returns:
            Float64 array of shape ``(len(df), len(columns))``.

        Raises:
            RuntimeError: If called before :meth:`fit`.

        Example:
            >>> X = scaler.transform(df_test)  # shape (n, len(columns))
        """
        if self._columns is None:
            raise RuntimeError(
                "FeatureScaler.transform() called before fit(). "
                "Call fit() first or load a pre-fitted scaler."
            )
        return self._scaler.transform(df[self._columns]).astype(np.float64)

    def fit_transform(self, df: pd.DataFrame, columns: list[str]) -> np.ndarray:
        """Convenience method: :meth:`fit` then :meth:`transform` in one call.

        Args:
            df: Input DataFrame.
            columns: Columns to scale.

        Returns:
            Scaled array of shape ``(len(df), len(columns))``.
        """
        return self.fit(df, columns).transform(df)

    def save(self, path: Path | str) -> None:
        """Pickle the fitted scaler to *path*.

        Creates any missing parent directories.

        Args:
            path: Destination file (e.g. ``checkpoints/vae/scaler.pkl``).

        Example:
            >>> scaler.save(Path("checkpoints/vae/scaler.pkl"))
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        _logger.info("FeatureScaler saved → %s", path)

    @classmethod
    def load(cls, path: Path | str) -> "FeatureScaler":
        """Load a pickled :class:`FeatureScaler` from *path*.

        Args:
            path: File previously written by :meth:`save`.

        Returns:
            The reconstructed, already-fitted :class:`FeatureScaler`.

        Raises:
            FileNotFoundError: If *path* does not exist.

        Example:
            >>> scaler = FeatureScaler.load("checkpoints/vae/scaler.pkl")
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Scaler file not found: {path}")
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        _logger.info("FeatureScaler loaded ← %s", path)
        return obj


# ---------------------------------------------------------------------------
# 3. fit_scaler_on_normal_only
# ---------------------------------------------------------------------------


def fit_scaler_on_normal_only(
    df: pd.DataFrame,
    label_col: str,
    scaler_type: ScalerType,
    feature_columns: list[str] | None = None,
) -> FeatureScaler:
    """Fit a :class:`FeatureScaler` exclusively on non-fraudulent rows.

    Critical for unsupervised models (VAE, LSTM-AE): the reconstruction
    error threshold is meaningful only if the model has **never** seen fraud
    during training.  Fitting the scaler on fraud rows would corrupt the
    mean / variance estimates and leak anomaly information into the scaling
    step.

    Args:
        df: Full training DataFrame (normal + fraud rows).
        label_col: Name of the binary fraud label column (``"Class"`` for CCF,
            ``"isFraud"`` for PaySim / IEEE-CIS).
        scaler_type: ``"standard"`` or ``"robust"`` — passed to
            :class:`FeatureScaler`.
        feature_columns: Columns to scale.  If ``None``, all numeric columns
            except *label_col* are used.

    Returns:
        A :class:`FeatureScaler` fitted only on rows where
        ``df[label_col] == 0``.

    Raises:
        ValueError: If no normal rows exist in *df*.

    Example:
        >>> scaler = fit_scaler_on_normal_only(df_train, "Class", "standard")
        >>> X_train = scaler.transform(df_train)
    """
    normal_df = df[df[label_col] == 0]
    if len(normal_df) == 0:
        raise ValueError(
            f"No normal rows found (label_col={label_col!r}, value=0). "
            "Cannot fit a scaler on an empty subset."
        )

    if feature_columns is None:
        feature_columns = [
            c for c in df.select_dtypes(include="number").columns
            if c != label_col
        ]

    _logger.info(
        "Fitting %s scaler on %d normal rows (%d features).",
        scaler_type, len(normal_df), len(feature_columns),
    )
    scaler = FeatureScaler(scaler_type=scaler_type)
    scaler.fit(normal_df, feature_columns)
    return scaler


# ---------------------------------------------------------------------------
# 4. PreprocessingConfig + apply_preprocessing
# ---------------------------------------------------------------------------


@dataclass
class PreprocessingConfig:
    """Configuration object for :func:`apply_preprocessing`.

    Attributes:
        dataset_name: Dataset identifier — ``"ccf"``, ``"paysim"``,
            or ``"ieee_cis"``.
        model_target: Downstream model — ``"iforest"``, ``"vae"``,
            or ``"lstm_ae"``.  Controls scaler type:
            ``iforest`` → ``RobustScaler``; ``vae`` / ``lstm_ae``
            → ``StandardScaler``.
        label_col: Name of the binary fraud label column.
        feature_columns: Explicit list of columns to scale.  If ``None``,
            all numeric columns (except *label_col*) are used after
            :func:`engineer_features`.
        checkpoints_dir: Directory under which ``{model_target}/scaler.pkl``
            is written.  Resolved relative to the project root if not
            absolute.
        fit_on_normal_only: When ``True`` (default), the scaler is fitted
            exclusively on rows with ``label_col == 0``.  Set to ``False``
            only when labels are unavailable (inference-time rescaling).
    """

    dataset_name: str
    model_target: ModelTarget
    label_col: str
    feature_columns: list[str] | None = None
    checkpoints_dir: Path = field(default_factory=lambda: Path("checkpoints"))
    fit_on_normal_only: bool = True


def apply_preprocessing(
    df: pd.DataFrame,
    config: PreprocessingConfig,
) -> pd.DataFrame:
    """Run the full preprocessing pipeline and return a ready-to-train DataFrame.

    Steps:

    1. :func:`engineer_features` — dataset-specific derived columns.
    2. Auto-detect feature columns when ``config.feature_columns`` is ``None``.
    3. Fit a :class:`FeatureScaler` — on normal rows only when
       ``config.fit_on_normal_only=True``.
    4. Persist the scaler to
       ``{checkpoints_dir}/{model_target}/scaler.pkl``.
    5. Replace feature columns with their scaled values in-place on a copy.

    The label column and any non-feature columns (string IDs, timestamps) are
    preserved unchanged.

    Args:
        df: Raw (or already-loaded) DataFrame; may contain fraud rows — the
            scaler is fitted on normal rows only when requested.
        config: :class:`PreprocessingConfig` controlling all parameters.

    Returns:
        A copy of *df* where ``config.feature_columns`` are replaced by
        their scaled float64 values.  All other columns are untouched.

    Example:
        >>> cfg = PreprocessingConfig(
        ...     dataset_name="ccf", model_target="vae", label_col="Class"
        ... )
        >>> df_ready = apply_preprocessing(df_raw, cfg)
        >>> df_ready["V1"].mean()  # ≈ 0.0 (StandardScaler on normal rows)
    """
    _logger.info(
        "apply_preprocessing: dataset=%r, model=%r, shape=%s",
        config.dataset_name, config.model_target, df.shape,
    )

    # --- 1. Feature engineering -------------------------------------------
    df = engineer_features(df, config.dataset_name)
    _logger.info("After engineer_features: %d columns", df.shape[1])

    # --- 2. Resolve feature columns ---------------------------------------
    feature_cols = config.feature_columns
    if feature_cols is None:
        feature_cols = [
            c for c in df.select_dtypes(include="number").columns
            if c != config.label_col
        ]
        _logger.debug("Auto-detected %d feature columns.", len(feature_cols))

    # --- 3. Determine scaler type -----------------------------------------
    scaler_type: ScalerType = (
        "robust" if config.model_target == "iforest" else "standard"
    )

    # --- 4. Fit scaler ----------------------------------------------------
    if config.fit_on_normal_only:
        scaler = fit_scaler_on_normal_only(
            df, config.label_col, scaler_type, feature_cols
        )
    else:
        scaler = FeatureScaler(scaler_type=scaler_type)
        scaler.fit(df, feature_cols)

    # --- 5. Save scaler ---------------------------------------------------
    checkpoints_dir = Path(config.checkpoints_dir)
    if not checkpoints_dir.is_absolute():
        try:
            checkpoints_dir = get_project_root() / checkpoints_dir
        except FileNotFoundError:
            pass  # running outside project tree (e.g. tests with tmp_path)
    scaler_path = checkpoints_dir / config.model_target / "scaler.pkl"
    scaler.save(scaler_path)

    # --- 6. Apply scaling -------------------------------------------------
    scaled_array = scaler.transform(df)
    result = df.copy()
    result[feature_cols] = scaled_array

    _logger.info(
        "Preprocessing complete: %d rows × %d features, scaler → %s",
        len(result), len(feature_cols), scaler_path,
    )
    return result


# ---------------------------------------------------------------------------
# 5. Temporal splits
# ---------------------------------------------------------------------------


def temporal_split(
    df: pd.DataFrame,
    time_col: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split of *df* into train / val / test sets.

    Rows are sorted by *time_col* before splitting so that the train set
    always precedes the validation set, which precedes the test set.  This
    prevents temporal leakage.

    Args:
        df: Input DataFrame containing *time_col*.
        time_col: Numeric column used to order transactions
            (``"Time"`` for CCF, ``"step"`` for PaySim).
        train_ratio: Fraction of rows for the training set.
        val_ratio: Fraction of rows for the validation set.  The remaining
            ``1 - train_ratio - val_ratio`` rows form the test set.

    Returns:
        A 3-tuple ``(train, val, test)`` of DataFrames, sorted chronologically
        and with reset integer indices.

    Raises:
        ValueError: If ratios are out of range.

    Example:
        >>> train, val, test = temporal_split(df_ccf, time_col="Time")
        >>> len(train) + len(val) + len(test) == len(df_ccf)
        True
    """
    if not (0 < train_ratio < 1) or not (0 < val_ratio < 1):
        raise ValueError(
            f"train_ratio and val_ratio must be in (0, 1); "
            f"got {train_ratio} and {val_ratio}."
        )
    if train_ratio + val_ratio >= 1:
        raise ValueError(
            f"train_ratio + val_ratio must be < 1; "
            f"got {train_ratio + val_ratio:.4f}."
        )

    df_sorted = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    n = len(df_sorted)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = df_sorted.iloc[:n_train].copy()
    val = df_sorted.iloc[n_train: n_train + n_val].copy()
    test = df_sorted.iloc[n_train + n_val:].copy()

    _logger.info(
        "temporal_split(%r): train=%d / val=%d / test=%d  "
        "(ratios %.2f / %.2f / %.2f).",
        time_col, len(train), len(val), len(test),
        train_ratio, val_ratio, 1 - train_ratio - val_ratio,
    )
    return train, val, test


def split_for_iforest(
    df: pd.DataFrame,
    label_col: str,
    time_col: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Temporal split for Isolation Forest — training set is **normal-only**.

    Isolation Forest is an unsupervised one-class classifier: it must only
    see normal transactions during training.  Val and test sets retain all
    rows (normal + fraud) for threshold calibration and final evaluation.

    Args:
        df: Full DataFrame including both normal and fraudulent rows.
        label_col: Binary fraud label column (0 = normal, 1 = fraud).
        time_col: Column used to sort chronologically before splitting.
        train_ratio: Fraction of *all* rows assigned to the pre-filter
            training window.
        val_ratio: Fraction of *all* rows assigned to the validation window.

    Returns:
        Dict with keys ``"train"``, ``"val"``, ``"test"`` mapped to
        DataFrames.  ``splits["train"]`` contains only rows where
        ``df[label_col] == 0``.

    Example:
        >>> splits = split_for_iforest(df_ccf, "Class", "Time")
        >>> splits["train"]["Class"].unique()
        array([0])
    """
    train_all, val, test = temporal_split(df, time_col, train_ratio, val_ratio)
    train_normal = train_all[train_all[label_col] == 0].copy()

    fraud_dropped = len(train_all) - len(train_normal)
    _logger.info(
        "split_for_iforest: train_normal=%d (dropped %d fraud rows), val=%d, test=%d.",
        len(train_normal), fraud_dropped, len(val), len(test),
    )
    return {"train": train_normal, "val": val, "test": test}


def split_for_vae(
    df: pd.DataFrame,
    label_col: str,
    time_col: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Temporal split for VAE — same contract as :func:`split_for_iforest`.

    The VAE is a deep generative model that reconstructs normal transaction
    distributions.  Like Isolation Forest, it must never see fraud during
    training, so the training set is filtered to normal-only rows.

    Args:
        df: Full DataFrame.
        label_col: Binary fraud label column.
        time_col: Column used to sort chronologically.
        train_ratio: Fraction of rows in the training window.
        val_ratio: Fraction of rows in the validation window.

    Returns:
        Dict with keys ``"train"`` (normal-only), ``"val"``, ``"test"``.

    Example:
        >>> splits = split_for_vae(df_ccf, "Class", "Time")
        >>> splits["train"]["Class"].sum()
        0
    """
    return split_for_iforest(df, label_col, time_col, train_ratio, val_ratio)
