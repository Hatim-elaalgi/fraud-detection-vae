"""Téléchargement du dataset Kaggle Credit Card Fraud (CCF).

Dataset : mlg-ulb/creditcardfraud
Fichier : creditcard.csv — 284 807 lignes, 31 colonnes
Référence : Dal Pozzolo et al. 2015 (docs/references.bib : dalpozzolo2015ccf)
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# Résolution de la racine du projet pour les imports relatifs au projet
_HERE = Path(__file__).resolve().parent
_ROOT = next(p for p in [_HERE, *_HERE.parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(_ROOT))

from src.utils.setup import get_logger  # noqa: E402

DATASET_SLUG = "mlg-ulb/creditcardfraud"
EXPECTED_FILE = "creditcard.csv"
EXPECTED_ROWS = 284_807
EXPECTED_COLS = 31

logger = get_logger("data.ccf")


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------


def _load_credentials(env_path: Path) -> None:
    """Charge les credentials Kaggle depuis le fichier .env.

    Supporte deux formats :
    - Nouveau token (KAGGLE_API_TOKEN=KGAT_...) — recommandé.
    - Legacy username + key (KAGGLE_USERNAME / KAGGLE_KEY).

    Args:
        env_path: Chemin vers le fichier .env du projet.

    Raises:
        EnvironmentError: Si aucune credential valide n'est trouvée.
    """
    load_dotenv(env_path, override=False)

    # Nouveau format : token KGAT
    token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
        logger.debug("Credentials Kaggle : token KAGGLE_API_TOKEN")
        return

    # Format legacy : username + key
    username = os.getenv("KAGGLE_USERNAME", "").strip()
    key = os.getenv("KAGGLE_KEY", "").strip()
    if username and key:
        os.environ["KAGGLE_USERNAME"] = username
        os.environ["KAGGLE_KEY"] = key
        logger.debug("Credentials Kaggle : username/key depuis %s", env_path)
        return

    raise EnvironmentError(
        "Aucune credential Kaggle trouvée. "
        f"Ajoutez KAGGLE_API_TOKEN dans {env_path} (copiez .env.example)."
    )


# ---------------------------------------------------------------------------
# Téléchargement
# ---------------------------------------------------------------------------


def download(raw_dir: Path, force: bool = False) -> Path:
    """Télécharge et décompresse le dataset CCF depuis Kaggle.

    Idempotent : si ``creditcard.csv`` existe déjà et ``force=False``,
    la fonction retourne immédiatement sans appel réseau.

    Args:
        raw_dir: Répertoire de destination (``data/raw/``).
        force: Si ``True``, retélécharge même si le fichier existe.

    Returns:
        Chemin absolu vers ``creditcard.csv``.

    Raises:
        RuntimeError: Si le téléchargement Kaggle échoue.
    """
    csv_path = raw_dir / EXPECTED_FILE

    if csv_path.exists() and not force:
        logger.info("CCF déjà présent (%s) — skip (--force pour forcer).", csv_path)
        return csv_path

    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Téléchargement de %s → %s …", DATASET_SLUG, raw_dir)

    try:
        import kaggle  # noqa: PLC0415

        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(DATASET_SLUG, path=str(raw_dir), unzip=True, quiet=False)
    except Exception as exc:
        # Tentative de fallback via l'interface zipfile si l'archive est déjà là
        zip_path = raw_dir / "creditcardfraud.zip"
        if zip_path.exists():
            logger.warning("API Kaggle a échoué (%s) — décompression de l'archive locale.", exc)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(raw_dir)
        else:
            raise RuntimeError(f"Téléchargement CCF échoué : {exc}") from exc

    logger.info("Téléchargement terminé.")
    return csv_path


# ---------------------------------------------------------------------------
# Vérification d'intégrité
# ---------------------------------------------------------------------------


def verify(csv_path: Path) -> dict[str, object]:
    """Vérifie l'intégrité du fichier CSV téléchargé.

    Args:
        csv_path: Chemin vers ``creditcard.csv``.

    Returns:
        Dictionnaire avec clés ``path``, ``size_mb``, ``rows``, ``cols``.

    Raises:
        FileNotFoundError: Si ``csv_path`` n'existe pas.
        ValueError: Si le nombre de lignes ou de colonnes est inattendu.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    df = pd.read_csv(csv_path, nrows=5)  # lecture partielle pour compter les colonnes
    n_cols = df.shape[1]

    # Comptage rapide des lignes sans charger tout le fichier en mémoire
    with csv_path.open("r", encoding="utf-8") as fh:
        n_rows = sum(1 for _ in fh) - 1  # -1 pour le header

    size_mb = csv_path.stat().st_size / 1e6

    if n_rows != EXPECTED_ROWS:
        raise ValueError(
            f"Nombre de lignes inattendu : {n_rows} (attendu {EXPECTED_ROWS})."
        )
    if n_cols != EXPECTED_COLS:
        raise ValueError(
            f"Nombre de colonnes inattendu : {n_cols} (attendu {EXPECTED_COLS})."
        )

    return {"path": csv_path, "size_mb": size_mb, "rows": n_rows, "cols": n_cols}


# ---------------------------------------------------------------------------
# Récapitulatif
# ---------------------------------------------------------------------------


def _print_recap(info: dict[str, object]) -> None:
    """Affiche un récapitulatif formaté après téléchargement.

    Args:
        info: Dictionnaire retourné par :func:`verify`.
    """
    logger.info("=" * 55)
    logger.info("RECAP — Kaggle Credit Card Fraud (CCF)")
    logger.info("  Fichier  : %s", info["path"])
    logger.info("  Taille   : %.1f MB", info["size_mb"])
    logger.info("  Lignes   : %s", f"{info['rows']:,}")
    logger.info("  Colonnes : %s", info["cols"])
    logger.info("=" * 55)


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée CLI du script de téléchargement CCF.

    Args:
        argv: Arguments CLI (``None`` → ``sys.argv``).

    Returns:
        Code de retour (0 = succès, 1 = erreur).
    """
    parser = argparse.ArgumentParser(
        description="Télécharge le dataset Kaggle Credit Card Fraud."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force le retéléchargement même si le fichier existe déjà.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=_ROOT,
        help="Racine du projet (défaut : détectée via pyproject.toml).",
    )
    args = parser.parse_args(argv)

    env_path = args.root / ".env"
    raw_dir = args.root / "data" / "raw"

    try:
        _load_credentials(env_path)
        csv_path = download(raw_dir, force=args.force)
        info = verify(csv_path)
        _print_recap(info)
        return 0
    except Exception as exc:
        logger.error("Échec : %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
