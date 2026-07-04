"""Raw dataset loader for the fraud detection PFE.

Single entry-point that resolves file paths from the project root and
returns a plain ``pd.DataFrame``, regardless of the dataset's naming
quirks (PaySim has a long hash-based filename that can vary).

Supported datasets:
    - ``"ccf"``      — Kaggle Credit Card Fraud (creditcard.csv)
    - ``"paysim"``   — PaySim mobile money simulator (PS_...log.csv)
    - ``"ieee_cis"`` — IEEE-CIS Fraud Detection (transaction + identity join)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.io import get_project_root
from src.utils.setup import get_logger

_logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Known file paths
# ---------------------------------------------------------------------------

_CCF_FILENAME = "creditcard.csv"

_PAYSIM_CANDIDATES = [
    "PS_20174392719_1491204439457_log.csv",
    "paysim.csv",
]

_IEEE_TXN = "train_transaction.csv"
_IEEE_IDN = "train_identity.csv"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_raw(
    dataset_name: str,
    data_dir: Path | str | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load a raw fraud dataset from disk.

    Args:
        dataset_name: Dataset identifier — ``"ccf"``, ``"paysim"``, or
            ``"ieee_cis"``.  Matching is case-insensitive.
        data_dir: Directory containing the raw CSV files.  Defaults to
            ``<project_root>/data/raw``.
        nrows: If given, only the first *nrows* rows are loaded (useful for
            quick demos on PaySim's 6.3 M-row file).

    Returns:
        DataFrame with all original columns from the raw file.

    Raises:
        FileNotFoundError: If the expected CSV file is not present.
        ValueError: If *dataset_name* is not recognised.

    Example:
        >>> df_ccf = load_raw("ccf")
        >>> df_ccf.shape
        (284807, 31)
    """
    if data_dir is None:
        data_dir = get_project_root() / "data" / "raw"
    data_dir = Path(data_dir)

    name = dataset_name.lower().replace("-", "_")

    if "ccf" in name or "kaggle" in name:
        return _load_ccf(data_dir, nrows)
    if "paysim" in name:
        return _load_paysim(data_dir, nrows)
    if "ieee" in name:
        return _load_ieee(data_dir, nrows)

    raise ValueError(
        f"Unknown dataset_name {dataset_name!r}. "
        "Choose one of: 'ccf', 'paysim', 'ieee_cis'."
    )


# ---------------------------------------------------------------------------
# Private loaders
# ---------------------------------------------------------------------------


def _load_ccf(data_dir: Path, nrows: int | None) -> pd.DataFrame:
    path = data_dir / _CCF_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"Kaggle CCF not found: {path}\n"
            "Run first:  make data-kaggle   (or: python -m src.data.download_kaggle_ccf)"
        )
    df = pd.read_csv(path, nrows=nrows)
    _logger.info("Loaded CCF: %d rows × %d cols from %s", *df.shape, path.name)
    return df


def _load_paysim(data_dir: Path, nrows: int | None) -> pd.DataFrame:
    # Try known filenames
    path: Path | None = None
    for candidate in _PAYSIM_CANDIDATES:
        p = data_dir / candidate
        if p.exists():
            path = p
            break

    # Fallback: any CSV larger than 1 GB in data_dir
    if path is None:
        for p in sorted(data_dir.glob("*.csv")):
            if p.stat().st_size > 1_000_000_000:
                path = p
                _logger.debug("PaySim: using fallback file %s", p.name)
                break

    if path is None:
        raise FileNotFoundError(
            f"PaySim CSV not found in {data_dir}\n"
            "Run first:  make data-paysim  (or: python -m src.data.download_paysim)"
        )

    df = pd.read_csv(path, nrows=nrows)
    _logger.info("Loaded PaySim: %d rows × %d cols from %s", *df.shape, path.name)
    return df


def _load_ieee(data_dir: Path, nrows: int | None) -> pd.DataFrame:
    ieee_dir = data_dir / "ieee-cis"
    txn_path = ieee_dir / _IEEE_TXN
    idn_path = ieee_dir / _IEEE_IDN

    if not txn_path.exists():
        raise FileNotFoundError(
            f"IEEE-CIS transaction file not found: {txn_path}\n"
            "Run first:  make data-ieee  (or: python -m src.data.download_ieee)"
        )

    txn = pd.read_csv(txn_path, nrows=nrows)
    if idn_path.exists():
        idn = pd.read_csv(idn_path)
        df = txn.merge(idn, on="TransactionID", how="left")
        _logger.info(
            "Loaded IEEE-CIS: %d rows × %d cols (transaction + identity join)",
            *df.shape,
        )
    else:
        df = txn
        _logger.warning(
            "IEEE-CIS identity file not found (%s) — using transaction-only (%d cols).",
            idn_path.name, df.shape[1],
        )
    return df
