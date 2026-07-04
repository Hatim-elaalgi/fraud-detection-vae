"""Téléchargement du dataset PaySim (simulation de transactions mobile money).

Dataset : ealaxi/paysim1
Fichier : PS_20174392719_1491204439457_log.csv — 6 362 620 lignes, 11 colonnes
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

DATASET_SLUG = "ealaxi/paysim1"
# Le nom de fichier exact peut varier selon la version du dataset ;
# on accepte tout CSV dans le dossier raw/ qui ressemble à PaySim.
EXPECTED_FILE_PATTERNS = [
    "PS_20174392719_1491204439457_log.csv",  # nom Kaggle historique
    "paysim.csv",                             # fallback si renommé
]
EXPECTED_ROWS = 6_362_620
EXPECTED_COLS = 11

logger = get_logger("data.paysim")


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
# Helpers
# ---------------------------------------------------------------------------


def _find_csv(raw_dir: Path) -> Path | None:
    """Cherche le fichier CSV PaySim dans raw_dir selon les patterns connus.

    Args:
        raw_dir: Répertoire ``data/raw/``.

    Returns:
        ``Path`` vers le CSV trouvé, ou ``None`` si absent.
    """
    for name in EXPECTED_FILE_PATTERNS:
        candidate = raw_dir / name
        if candidate.exists():
            return candidate
    # Recherche générique : tout CSV de plus de 1 GB dans raw_dir
    for p in raw_dir.glob("*.csv"):
        if p.stat().st_size > 1e9:
            logger.debug("CSV générique détecté : %s", p.name)
            return p
    return None


# ---------------------------------------------------------------------------
# Téléchargement
# ---------------------------------------------------------------------------


def download(raw_dir: Path, force: bool = False) -> Path:
    """Télécharge et décompresse PaySim depuis Kaggle.

    Idempotent : si le fichier CSV existe et que ``force=False``,
    retourne immédiatement sans appel réseau.

    Args:
        raw_dir: Répertoire de destination (``data/raw/``).
        force: Si ``True``, retélécharge même si le fichier existe.

    Returns:
        Chemin absolu vers le CSV PaySim.

    Raises:
        RuntimeError: Si le téléchargement Kaggle échoue.
    """
    existing = _find_csv(raw_dir)
    if existing and not force:
        logger.info("PaySim déjà présent (%s) — skip (--force pour forcer).", existing)
        return existing

    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Téléchargement de %s → %s …", DATASET_SLUG, raw_dir)
    logger.warning(
        "PaySim fait ~470 MB compressé / ~1.5 GB décompressé. "
        "Patience selon votre connexion."
    )

    try:
        import kaggle  # noqa: PLC0415

        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(DATASET_SLUG, path=str(raw_dir), unzip=True, quiet=False)
    except Exception as exc:
        zip_path = raw_dir / "paysim1.zip"
        if zip_path.exists():
            logger.warning("API Kaggle a échoué (%s) — décompression locale.", exc)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(raw_dir)
        else:
            raise RuntimeError(f"Téléchargement PaySim échoué : {exc}") from exc

    csv_path = _find_csv(raw_dir)
    if csv_path is None:
        raise RuntimeError(
            "Téléchargement terminé mais aucun CSV PaySim trouvé dans "
            f"{raw_dir}. Vérifiez le contenu du dossier."
        )

    logger.info("Téléchargement PaySim terminé → %s", csv_path.name)
    return csv_path


# ---------------------------------------------------------------------------
# Vérification d'intégrité
# ---------------------------------------------------------------------------


def verify(csv_path: Path) -> dict[str, object]:
    """Vérifie l'intégrité du CSV PaySim.

    Compte les lignes sans charger tout le fichier en mémoire (>1 GB).

    Args:
        csv_path: Chemin vers le CSV PaySim.

    Returns:
        Dictionnaire avec ``path``, ``size_mb``, ``rows``, ``cols``.

    Raises:
        FileNotFoundError: Si ``csv_path`` n'existe pas.
        ValueError: Si le nombre de lignes ou de colonnes est inattendu.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    import pandas as pd  # noqa: PLC0415

    # Lire seulement 5 lignes pour compter les colonnes — évite de charger 1.5 GB
    sample = pd.read_csv(csv_path, nrows=5)
    n_cols = sample.shape[1]

    with csv_path.open("r", encoding="utf-8") as fh:
        n_rows = sum(1 for _ in fh) - 1  # -1 header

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
    logger.info("RECAP — PaySim Mobile Money Fraud")
    logger.info("  Fichier  : %s", info["path"])
    logger.info("  Taille   : %.1f MB", info["size_mb"])
    logger.info("  Lignes   : %s", f"{info['rows']:,}")
    logger.info("  Colonnes : %s", info["cols"])
    logger.info("=" * 55)


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée CLI du script de téléchargement PaySim.

    Args:
        argv: Arguments CLI (``None`` → ``sys.argv``).

    Returns:
        Code de retour (0 = succès, 1 = erreur).
    """
    parser = argparse.ArgumentParser(
        description="Télécharge le dataset PaySim depuis Kaggle."
    )
    parser.add_argument("--force", action="store_true", help="Force le retéléchargement.")
    parser.add_argument("--root", type=Path, default=_ROOT)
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
