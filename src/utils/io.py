"""Utilitaires d'entrées/sorties : JSON, Pickle et gestion de chemins.

Toutes les fonctions acceptent indifféremment ``str`` ou ``pathlib.Path``
et garantissent la création du répertoire parent avant toute écriture.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    """Sérialise *data* en JSON et écrit le résultat dans *path*.

    Crée les répertoires parents manquants si nécessaire.

    Args:
        data: Objet sérialisable JSON (dict, list, str, int, float, bool,
            None et leurs compositions).
        path: Chemin de destination (``str`` ou ``Path``).
        indent: Indentation de la sortie JSON (défaut : 2).

    Examples:
        >>> import tempfile, pathlib
        >>> tmp = pathlib.Path(tempfile.mkdtemp()) / "out.json"
        >>> save_json({"key": 1}, tmp)
        >>> tmp.exists()
        True
    """
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    """Charge et désérialise un fichier JSON.

    Args:
        path: Chemin vers le fichier JSON.

    Returns:
        Objet Python correspondant au contenu JSON.

    Raises:
        FileNotFoundError: Si *path* n'existe pas.
        json.JSONDecodeError: Si le fichier n'est pas un JSON valide.

    Examples:
        >>> import tempfile, pathlib
        >>> tmp = pathlib.Path(tempfile.mkdtemp()) / "data.json"
        >>> tmp.write_text('[1, 2, 3]', encoding='utf-8')
        10
        >>> load_json(tmp)
        [1, 2, 3]
    """
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Pickle
# ---------------------------------------------------------------------------


def save_pickle(obj: Any, path: str | Path) -> None:
    """Sérialise *obj* avec pickle et l'écrit dans *path*.

    Crée les répertoires parents manquants si nécessaire.

    Args:
        obj: N'importe quel objet Python sérialisable par pickle.
        path: Chemin de destination (``str`` ou ``Path``).

    Examples:
        >>> import tempfile, pathlib
        >>> tmp = pathlib.Path(tempfile.mkdtemp()) / "model.pkl"
        >>> save_pickle({"a": [1, 2]}, tmp)
        >>> tmp.exists()
        True
    """
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: str | Path) -> Any:
    """Charge et désérialise un fichier pickle.

    Args:
        path: Chemin vers le fichier pickle.

    Returns:
        Objet Python reconstruit depuis le fichier.

    Raises:
        FileNotFoundError: Si *path* n'existe pas.

    Examples:
        >>> import tempfile, pathlib
        >>> tmp = pathlib.Path(tempfile.mkdtemp()) / "obj.pkl"
        >>> save_pickle([10, 20, 30], tmp)
        >>> load_pickle(tmp)
        [10, 20, 30]
    """
    with Path(path).open("rb") as fh:
        return pickle.load(fh)  # noqa: S301


# ---------------------------------------------------------------------------
# Gestion de chemins
# ---------------------------------------------------------------------------


def ensure_dir(path: str | Path) -> Path:
    """Crée le répertoire *path* (et ses parents) s'il n'existe pas encore.

    Idempotent : ne lève pas d'exception si le dossier existe déjà.

    Args:
        path: Chemin du répertoire à créer.

    Returns:
        ``Path`` absolu du répertoire (créé ou préexistant).

    Examples:
        >>> import tempfile, pathlib
        >>> base = pathlib.Path(tempfile.mkdtemp())
        >>> new = base / "a" / "b" / "c"
        >>> result = ensure_dir(new)
        >>> result.is_dir()
        True
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_project_root() -> Path:
    """Retourne la racine du projet en cherchant ``pyproject.toml``.

    Remonte l'arborescence depuis ce fichier source jusqu'à trouver un
    ``pyproject.toml``. Lève une ``FileNotFoundError`` si aucun n'est trouvé
    (protection contre une exécution hors du projet).

    Returns:
        ``Path`` absolu du répertoire racine contenant ``pyproject.toml``.

    Raises:
        FileNotFoundError: Si ``pyproject.toml`` est introuvable dans toute
            la hiérarchie des parents.

    Examples:
        >>> root = get_project_root()
        >>> (root / "pyproject.toml").exists()
        True
    """
    current = Path(__file__).resolve()
    for parent in [current, *current.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError(
        "pyproject.toml introuvable en remontant depuis "
        f"{current} — assurez-vous d'exécuter ce code depuis le projet."
    )
