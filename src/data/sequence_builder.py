"""Sequence building utilities for LSTM-Autoencoder fraud detection.

Designed for PaySim, which provides a ``nameOrig`` user identifier and a
``step`` timestamp — making it the only dataset in this PFE where natural
per-user sequences can be constructed without heuristic proxies.

Typical workflow::

    seqs, user_ids, labels = build_user_sequences(
        df_scaled,
        user_col="nameOrig",
        time_col="step",
        feature_cols=["amount_log", "balance_diff_orig", "balance_diff_dest"],
        label_col="isFraud",
        window=10,
    )
    splits = split_sequences_by_user(seqs, user_ids, labels=labels)
    dataset = FraudSequenceDataset(
        sequences=splits["train"]["sequences"],
        labels=splits["train"]["labels"],
        max_len=10,
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.utils.data

from src.utils.setup import get_logger

_logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 1. build_user_sequences
# ---------------------------------------------------------------------------


def build_user_sequences(
    df: pd.DataFrame,
    user_col: str = "nameOrig",
    time_col: str = "step",
    feature_cols: list[str] | None = None,
    label_col: str | None = None,
    window: int = 10,
    min_transactions: int = 3,
) -> tuple[list[np.ndarray], list[str], list[int]]:
    """Group transactions by user and cut them into sliding-window sequences.

    For each user with at least *min_transactions* transactions, the function
    sorts by *time_col*, then produces ``n_txn - window + 1`` overlapping
    windows of length *window* (stride = 1).  Users with fewer transactions
    than *min_transactions* are silently skipped.

    Note:
        If ``min_transactions < window``, users that pass the threshold but
        have fewer than *window* transactions still produce zero sequences.
        Set ``min_transactions >= window`` to avoid this.

    Args:
        df: Pre-processed DataFrame.  All numeric columns (except *user_col*,
            *time_col*, and *label_col*) are used as features when
            *feature_cols* is ``None``.
        user_col: Column identifying the account / user.
        time_col: Column used to sort transactions chronologically.
        feature_cols: Explicit list of feature columns to include in each
            sequence array.  Auto-detected (numeric, minus exclusions) when
            ``None``.
        label_col: Binary fraud label column.  If provided, each window is
            labelled ``1`` when **any** transaction in that window is fraud
            (weak supervision — the label is for evaluation only, never for
            training the LSTM-AE).  Defaults to ``None`` (all labels = 0).
        window: Length of each sliding window (number of time steps).
        min_transactions: Minimum number of transactions a user must have to
            be included.

    Returns:
        A 3-tuple ``(sequences, user_ids, labels)`` where:

        - ``sequences``  — ``list[np.ndarray]``, each of shape
          ``(window, n_features)`` and dtype ``float64``.
        - ``user_ids``   — ``list[str]``, one entry per sequence, giving the
          originating user.  Passed directly to
          :func:`split_sequences_by_user`.
        - ``labels``     — ``list[int]``, 0 or 1 per sequence.

    Example:
        >>> seqs, uids, lbls = build_user_sequences(df, window=5)
        >>> seqs[0].shape
        (5, n_features)
    """
    # Resolve feature columns
    if feature_cols is None:
        _exclude = {user_col, time_col}
        if label_col:
            _exclude.add(label_col)
        feature_cols = [
            c for c in df.select_dtypes(include="number").columns
            if c not in _exclude
        ]

    sequences: list[np.ndarray] = []
    seq_user_ids: list[str] = []
    seq_labels: list[int] = []
    n_skipped = 0

    for user_id, user_df in df.groupby(user_col, sort=False):
        n_txn = len(user_df)
        if n_txn < min_transactions:
            n_skipped += 1
            continue
        if n_txn < window:
            continue  # passes min_transactions but cannot fill a full window

        user_df = user_df.sort_values(time_col, kind="mergesort")
        feat_array = user_df[feature_cols].to_numpy(dtype=np.float64)

        label_array: np.ndarray | None = None
        if label_col is not None:
            label_array = user_df[label_col].to_numpy()

        for start in range(n_txn - window + 1):
            end = start + window
            sequences.append(feat_array[start:end])
            seq_user_ids.append(str(user_id))
            if label_array is not None:
                seq_labels.append(int(label_array[start:end].any()))
            else:
                seq_labels.append(0)

    _logger.info(
        "build_user_sequences: %d users → %d sequences "
        "(%d users skipped, window=%d, min_transactions=%d).",
        df[user_col].nunique() - n_skipped,
        len(sequences),
        n_skipped,
        window,
        min_transactions,
    )
    return sequences, seq_user_ids, seq_labels


# ---------------------------------------------------------------------------
# 2. pad_sequences
# ---------------------------------------------------------------------------


def pad_sequences(
    sequences: list[np.ndarray],
    max_len: int = 10,
    pad_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad a list of variable-length sequences to the same length.

    Padding is added **after** the real time-steps (post-padding).  Sequences
    longer than *max_len* are truncated by keeping the **most recent**
    ``max_len`` steps (i.e. the last *max_len* rows are kept).

    Args:
        sequences: List of arrays.  Each array must have shape
            ``(seq_len,)`` or ``(seq_len, n_features)``.  1-D arrays are
            automatically reshaped to ``(seq_len, 1)``.
        max_len: Target sequence length after padding / truncation.
        pad_value: Scalar fill value for padded positions.

    Returns:
        A 2-tuple ``(padded, mask)`` where:

        - ``padded`` — ``float64`` array of shape
          ``(n_sequences, max_len, n_features)``.
        - ``mask``   — ``float32`` array of shape ``(n_sequences, max_len)``,
          with ``1`` at real time-steps and ``0`` at padded positions.  Pass
          this to the LSTM-AE loss to exclude padding from gradient updates.

    Raises:
        ValueError: When *sequences* is empty.

    Example:
        >>> padded, mask = pad_sequences([np.ones((3, 5)), np.ones((7, 5))], max_len=5)
        >>> padded.shape, mask.shape
        ((2, 5, 5), (2, 5))
    """
    if not sequences:
        raise ValueError("sequences must be non-empty.")

    # Normalise to 2-D
    def _to_2d(arr: np.ndarray) -> np.ndarray:
        return arr.reshape(-1, 1) if arr.ndim == 1 else arr

    seqs_2d = [_to_2d(s) for s in sequences]
    n_features = seqs_2d[0].shape[1]
    n = len(seqs_2d)

    padded = np.full((n, max_len, n_features), fill_value=pad_value, dtype=np.float64)
    mask = np.zeros((n, max_len), dtype=np.float32)

    for i, seq in enumerate(seqs_2d):
        seq_len = seq.shape[0]
        if seq_len >= max_len:
            padded[i] = seq[-max_len:]      # truncate: keep most recent
            mask[i] = 1.0
        else:
            padded[i, :seq_len] = seq
            mask[i, :seq_len] = 1.0

    return padded, mask


# ---------------------------------------------------------------------------
# 3. label_sequence
# ---------------------------------------------------------------------------


def label_sequence(seq_df: pd.DataFrame, label_col: str = "isFraud") -> int:
    """Assign a binary label to a transaction window.

    A sequence is labelled **positive** (fraud) when **at least one**
    transaction in the window carries ``label_col == 1``.

    Important:
        This label is used **only for evaluation** (computing recall, AUC-PR
        on test windows).  The LSTM-AE is trained exclusively on normal
        sequences — fraud labels must never influence the reconstruction loss.

    Args:
        seq_df: DataFrame slice corresponding to one sliding window, as
            produced by iterating over the group inside
            :func:`build_user_sequences`.
        label_col: Name of the binary fraud column.

    Returns:
        ``1`` if any row has ``label_col == 1``, else ``0``.

    Example:
        >>> label_sequence(window_df, label_col="isFraud")
        1
    """
    return int(seq_df[label_col].any())


# ---------------------------------------------------------------------------
# 4. split_sequences_by_user
# ---------------------------------------------------------------------------


def split_sequences_by_user(
    sequences: list[np.ndarray],
    user_ids: list[str],
    labels: list[int] | None = None,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, dict[str, list]]:
    """Split sequences into train / val / test sets **by user**.

    The split is performed on the set of unique user IDs, not on individual
    sequences.  This guarantees that every sequence produced by a given user
    lands in exactly one split, preventing temporal leakage where the model
    sees the beginning of a user's history during training and the end during
    validation.

    Args:
        sequences: List of sequence arrays, one per window.
        user_ids: List of user IDs, one per sequence (same order).
            Produced by :func:`build_user_sequences`.
        labels: Binary labels, one per sequence.  Defaults to all-zero when
            ``None``.
        train_ratio: Fraction of **users** assigned to the training split.
        val_ratio: Fraction of **users** assigned to the validation split.
            The remaining users form the test split
            (``test_ratio = 1 - train_ratio - val_ratio``).
        seed: Random seed for user shuffling (reproducibility).

    Returns:
        Dict with three keys ``"train"``, ``"val"``, ``"test"``, each
        mapping to a sub-dict with:

        - ``"sequences"`` — ``list[np.ndarray]``
        - ``"user_ids"``  — ``list[str]``
        - ``"labels"``    — ``list[int]``

    Raises:
        ValueError: If ``len(sequences) != len(user_ids)``, or if ratios do
            not satisfy ``0 < train_ratio + val_ratio < 1``.

    Example:
        >>> splits = split_sequences_by_user(seqs, uids, labels=lbls)
        >>> train_users = set(splits["train"]["user_ids"])
        >>> val_users   = set(splits["val"]["user_ids"])
        >>> assert train_users.isdisjoint(val_users)   # no leakage
    """
    if len(sequences) != len(user_ids):
        raise ValueError(
            f"sequences and user_ids must have the same length; "
            f"got {len(sequences)} and {len(user_ids)}."
        )
    if not (0 < train_ratio + val_ratio < 1):
        raise ValueError(
            f"train_ratio + val_ratio must be in (0, 1); "
            f"got {train_ratio} + {val_ratio} = {train_ratio + val_ratio}."
        )

    if labels is None:
        labels = [0] * len(sequences)

    # Shuffle unique users deterministically
    unique_users = list(dict.fromkeys(user_ids))   # preserves first-seen order, deduplicates
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_users)

    n = len(unique_users)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_set = set(unique_users[:n_train])
    val_set = set(unique_users[n_train: n_train + n_val])
    # test_set is everything else (implicit)

    result: dict[str, dict[str, list]] = {
        "train": {"sequences": [], "user_ids": [], "labels": []},
        "val":   {"sequences": [], "user_ids": [], "labels": []},
        "test":  {"sequences": [], "user_ids": [], "labels": []},
    }

    for seq, uid, lbl in zip(sequences, user_ids, labels):
        if uid in train_set:
            split = "train"
        elif uid in val_set:
            split = "val"
        else:
            split = "test"
        result[split]["sequences"].append(seq)
        result[split]["user_ids"].append(uid)
        result[split]["labels"].append(lbl)

    _logger.info(
        "split_sequences_by_user: train=%d / val=%d / test=%d sequences "
        "(%d / %d / %d users).",
        len(result["train"]["sequences"]),
        len(result["val"]["sequences"]),
        len(result["test"]["sequences"]),
        len(train_set),
        len(val_set),
        n - len(train_set) - len(val_set),
    )
    return result


# ---------------------------------------------------------------------------
# 5. FraudSequenceDataset
# ---------------------------------------------------------------------------


class FraudSequenceDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for variable-length fraud transaction sequences.

    Handles padding and mask computation internally so that DataLoaders
    receive uniform-shape batches.

    Args:
        sequences: List of ``np.ndarray``, each of shape
            ``(seq_len, n_features)`` (or ``(seq_len,)`` for 1-D).
            Sequences are padded / truncated to *max_len* at construction
            time.
        labels: Binary fraud label per sequence (0 = normal, 1 = fraud).
            Used during evaluation; **never** used in the LSTM-AE training
            loss.
        max_len: Uniform time-step dimension after padding.
        pad_value: Fill value for padded positions (default 0.0).

    Returns (per ``__getitem__``):
        A 3-tuple:

        - ``sequence_tensor`` — ``torch.FloatTensor``, shape
          ``(max_len, n_features)``.
        - ``mask_tensor``     — ``torch.FloatTensor``, shape ``(max_len,)``.
          ``1`` at real steps, ``0`` at padded steps.
        - ``label``           — ``torch.LongTensor`` scalar, 0 or 1.

    Example:
        >>> dataset = FraudSequenceDataset(seqs, labels, max_len=10)
        >>> seq_t, mask_t, lbl = dataset[0]
        >>> seq_t.shape
        torch.Size([10, n_features])
    """

    def __init__(
        self,
        sequences: list[np.ndarray],
        labels: list[int] | np.ndarray,
        max_len: int = 10,
        pad_value: float = 0.0,
    ) -> None:
        self._padded, self._masks = pad_sequences(
            sequences, max_len=max_len, pad_value=pad_value
        )
        self._labels = np.asarray(labels, dtype=np.int64)
        if len(self._padded) != len(self._labels):
            raise ValueError(
                f"sequences and labels must have the same length; "
                f"got {len(self._padded)} and {len(self._labels)}."
            )

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self._padded[idx]).float(),
            torch.from_numpy(self._masks[idx]).float(),
            torch.tensor(self._labels[idx], dtype=torch.long),
        )
