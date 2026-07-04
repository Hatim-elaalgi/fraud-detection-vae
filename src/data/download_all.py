"""Script méta — télécharge les trois datasets dans l'ordre.

Exécute successivement :
  1. Kaggle Credit Card Fraud (CCF) — mlg-ulb/creditcardfraud
  2. IEEE-CIS Fraud Detection     — ieee-fraud-detection (compétition)
  3. PaySim                        — ealaxi/paysim1

Si un téléchargement échoue, les suivants sont quand même tentés.
Le script se termine avec un code non-nul si au moins un a échoué.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = next(p for p in [_HERE, *_HERE.parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(_ROOT))

from src.data import download_ieee, download_kaggle_ccf, download_paysim  # noqa: E402
from src.utils.setup import get_logger  # noqa: E402

logger = get_logger("data.all")

# Ordre d'exécution et modules associés
_SCRIPTS: list[tuple[str, object]] = [
    ("Kaggle CCF", download_kaggle_ccf),
    ("IEEE-CIS", download_ieee),
    ("PaySim", download_paysim),
]


def run_all(root: Path, force: bool = False) -> dict[str, bool]:
    """Exécute les trois scripts de téléchargement dans l'ordre.

    Continue même si l'un échoue, et remonte un résumé final.

    Args:
        root: Racine du projet.
        force: Passe ``--force`` à chaque sous-script.

    Returns:
        Dictionnaire ``{nom_dataset: succès}`` pour chaque dataset.
    """
    argv = ["--root", str(root)]
    if force:
        argv.append("--force")

    results: dict[str, bool] = {}

    for name, module in _SCRIPTS:
        logger.info("")
        logger.info("━" * 55)
        logger.info("  Démarrage : %s", name)
        logger.info("━" * 55)
        try:
            code = module.main(argv)
            success = code == 0
        except Exception as exc:
            logger.error("[%s] Exception non gérée : %s", name, exc)
            success = False

        results[name] = success
        status = "✓ OK" if success else "✗ ÉCHEC"
        logger.info("[%s] → %s", name, status)

    return results


def _print_summary(results: dict[str, bool]) -> None:
    """Affiche le tableau récapitulatif final.

    Args:
        results: Dictionnaire ``{nom_dataset: succès}`` retourné par :func:`run_all`.
    """
    logger.info("")
    logger.info("=" * 55)
    logger.info("RÉSUMÉ FINAL — download_all")
    logger.info("=" * 55)
    for name, ok in results.items():
        icon = "✓" if ok else "✗"
        logger.info("  %s  %s", icon, name)
    n_ok = sum(results.values())
    logger.info("─" * 55)
    logger.info("  %d / %d datasets téléchargés avec succès.", n_ok, len(results))
    logger.info("=" * 55)


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée CLI du script méta.

    Args:
        argv: Arguments CLI (``None`` → ``sys.argv``).

    Returns:
        0 si tous les datasets ont été téléchargés, 1 si au moins un a échoué.
    """
    parser = argparse.ArgumentParser(
        description="Télécharge les trois datasets du PFE (CCF, IEEE-CIS, PaySim)."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force le retéléchargement de tous les datasets.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=_ROOT,
        help="Racine du projet.",
    )
    args = parser.parse_args(argv)

    results = run_all(root=args.root, force=args.force)
    _print_summary(results)

    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
