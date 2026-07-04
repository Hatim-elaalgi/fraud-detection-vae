"""Téléchargement du dataset IEEE-CIS Fraud Detection (compétition Kaggle).

Compétition : ieee-fraud-detection
Fichiers attendus dans data/raw/ieee-cis/ :
  - train_transaction.csv
  - train_identity.csv
  - test_transaction.csv
  - test_identity.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

from dotenv import load_dotenv

_HERE = Path(__file__).resolve().parent
_ROOT = next(p for p in [_HERE, *_HERE.parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(_ROOT))

from src.utils.setup import get_logger  # noqa: E402

COMPETITION_SLUG = "ieee-fraud-detection"
IEEE_DIR = "ieee-cis"
EXPECTED_FILES = [
    "train_transaction.csv",
    "train_identity.csv",
    "test_transaction.csv",
    "test_identity.csv",
]

logger = get_logger("data.ieee")


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------


def _load_credentials(env_path: Path) -> None:
    """Charge les credentials Kaggle depuis le fichier .env.

    Supporte deux formats :
    - Nouveau token (KAGGLE_API_TOKEN=KGAT_...) — recommandé.
    - Legacy username + key (KAGGLE_USERNAME / KAGGLE_KEY).

    Note : IEEE-CIS est une compétition Kaggle — vous devez avoir
    accepté les règles sur kaggle.com/c/ieee-fraud-detection avant
    de pouvoir télécharger les données.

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
    """Télécharge et décompresse les fichiers IEEE-CIS depuis Kaggle.

    Idempotent : si les quatre fichiers CSV existent déjà et ``force=False``,
    retourne immédiatement sans appel réseau.

    Args:
        raw_dir: Répertoire parent de ``ieee-cis/`` (``data/raw/``).
        force: Si ``True``, retélécharge même si les fichiers existent.

    Returns:
        Chemin absolu vers le répertoire ``data/raw/ieee-cis/``.

    Raises:
        RuntimeError: Si le téléchargement Kaggle échoue.
    """
    out_dir = raw_dir / IEEE_DIR
    existing = [f for f in EXPECTED_FILES if (out_dir / f).exists()]

    if len(existing) == len(EXPECTED_FILES) and not force:
        logger.info(
            "IEEE-CIS déjà complet (%d/%d fichiers) — skip (--force pour forcer).",
            len(existing),
            len(EXPECTED_FILES),
        )
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Téléchargement de la compétition %s → %s …", COMPETITION_SLUG, out_dir)
    logger.info(
        "Prérequis : avoir accepté les règles sur "
        "https://www.kaggle.com/c/ieee-fraud-detection/rules"
    )

    try:
        import kaggle  # noqa: PLC0415

        kaggle.api.authenticate()
        kaggle.api.competition_download_files(
            COMPETITION_SLUG, path=str(out_dir), quiet=False
        )
    except Exception as exc:
        # Fallback : décompresser une archive déjà présente
        zip_path = out_dir / f"{COMPETITION_SLUG}.zip"
        if zip_path.exists():
            logger.warning("API Kaggle a échoué (%s) — décompression locale.", exc)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(out_dir)
        else:
            raise RuntimeError(
                f"Téléchargement IEEE-CIS échoué : {exc}\n"
                "Conseil : vérifiez que vous avez accepté les règles de la compétition."
            ) from exc

    # Certaines archives Kaggle sont des zip de zips — décompresser les archives internes
    for z in out_dir.glob("*.zip"):
        logger.info("Décompression de %s …", z.name)
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(out_dir)
        z.unlink()

    logger.info("Téléchargement IEEE-CIS terminé.")
    return out_dir


# ---------------------------------------------------------------------------
# Vérification d'intégrité
# ---------------------------------------------------------------------------


def verify(out_dir: Path) -> dict[str, object]:
    """Vérifie la présence des quatre fichiers CSV attendus.

    Args:
        out_dir: Répertoire ``data/raw/ieee-cis/``.

    Returns:
        Dictionnaire avec ``path``, ``files`` (liste des fichiers trouvés),
        ``sizes_mb`` (dict nom → taille en MB).

    Raises:
        FileNotFoundError: Si ``out_dir`` n'existe pas.
        ValueError: Si au moins un fichier attendu est manquant.
    """
    if not out_dir.exists():
        raise FileNotFoundError(f"Répertoire IEEE-CIS introuvable : {out_dir}")

    missing = [f for f in EXPECTED_FILES if not (out_dir / f).exists()]
    if missing:
        raise ValueError(
            f"Fichiers manquants dans {out_dir} : {missing}"
        )

    sizes_mb = {f: (out_dir / f).stat().st_size / 1e6 for f in EXPECTED_FILES}
    return {"path": out_dir, "files": EXPECTED_FILES, "sizes_mb": sizes_mb}


# ---------------------------------------------------------------------------
# Récapitulatif
# ---------------------------------------------------------------------------


def _print_recap(info: dict[str, object]) -> None:
    """Affiche un récapitulatif formaté après téléchargement.

    Args:
        info: Dictionnaire retourné par :func:`verify`.
    """
    logger.info("=" * 55)
    logger.info("RECAP — IEEE-CIS Fraud Detection")
    logger.info("  Répertoire : %s", info["path"])
    for fname, size in info["sizes_mb"].items():
        logger.info("  %-30s %.1f MB", fname, size)
    logger.info("=" * 55)


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée CLI du script de téléchargement IEEE-CIS.

    Args:
        argv: Arguments CLI (``None`` → ``sys.argv``).

    Returns:
        Code de retour (0 = succès, 1 = erreur).
    """
    parser = argparse.ArgumentParser(
        description="Télécharge le dataset IEEE-CIS Fraud Detection (compétition Kaggle)."
    )
    parser.add_argument("--force", action="store_true", help="Force le retéléchargement.")
    parser.add_argument("--root", type=Path, default=_ROOT)
    args = parser.parse_args(argv)

    env_path = args.root / ".env"
    raw_dir = args.root / "data" / "raw"

    try:
        _load_credentials(env_path)
        out_dir = download(raw_dir, force=args.force)
        info = verify(out_dir)
        _print_recap(info)
        return 0
    except Exception as exc:
        logger.error("Échec : %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
