"""Utilitaires de configuration transverses du projet.

Regroupe : initialisation des seeds, construction du logger, détection du
device CUDA, comptage des paramètres d'un modèle, résumé de modèle et
timer contextuel.
"""

from __future__ import annotations

import logging
import random
import time
from logging import Logger
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

if TYPE_CHECKING:
    pass

# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------


def set_seed(seed: int = 42) -> None:
    """Fixe toutes les sources d'aléatoire pour la reproductibilité.

    Couvre : ``random``, ``numpy``, ``torch`` CPU, ``torch`` CUDA (si
    disponible), et force le mode déterministe de cuDNN.

    Args:
        seed: Valeur de la graine (entier non négatif).

    Examples:
        >>> set_seed(0)
        >>> import torch
        >>> torch.rand(1).item() == torch.rand(1).item()  # après re-seed
        False
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Force le comportement déterministe — léger surcoût de performance acceptable
    # pour garantir la reproductibilité des expériences PFE.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

_FMT = "[%(asctime)s][%(name)s][%(levelname)s] %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    log_file: str | None = None,
    level: int = logging.INFO,
) -> Logger:
    """Construit un logger formaté avec StreamHandler et FileHandler optionnel.

    Si un logger portant ce ``name`` existe déjà (même instance Python), les
    handlers existants sont réutilisés pour éviter la duplication de lignes.

    Args:
        name: Identifiant du logger (ex. ``"training.vae"``).
        log_file: Chemin vers le fichier de log. Si ``None``, seul la
            console est utilisée.
        level: Niveau de log (ex. ``logging.DEBUG``, ``logging.INFO``).

    Returns:
        Instance de ``logging.Logger`` configurée.

    Examples:
        >>> logger = get_logger("test", level=logging.DEBUG)
        >>> logger.name
        'test'
        >>> len(logger.handlers)
        1
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(_FMT, datefmt=_DATE_FMT)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------


def get_device() -> torch.device:
    """Retourne le device disponible et affiche les informations GPU.

    Détecte CUDA automatiquement. Sur GTX 1650 Ti (Compute Capability 7.5),
    active ``cudnn.benchmark`` pour optimiser les convolutions répétées.

    Returns:
        ``torch.device("cuda")`` si CUDA est disponible, sinon
        ``torch.device("cpu")``.

    Examples:
        >>> import torch
        >>> device = get_device()
        >>> isinstance(device, torch.device)
        True
        >>> device.type in ("cuda", "cpu")
        True
    """
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1024**3
        print(
            f"Device : cuda — {torch.cuda.get_device_name(0)} "
            f"({vram_gb:.1f} GB VRAM, CC {props.major}.{props.minor})"
        )
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")

    print("Device : cpu  (CUDA non disponible)")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Comptage des paramètres
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Compte les paramètres total, entraînables et gelés d'un modèle.

    Args:
        model: N'importe quel ``nn.Module``.

    Returns:
        Dictionnaire avec les clés ``"total"``, ``"trainable"`` et
        ``"non_trainable"``.

    Examples:
        >>> import torch.nn as nn
        >>> m = nn.Linear(4, 2)
        >>> counts = count_parameters(m)
        >>> counts["total"]
        10
        >>> counts["trainable"] == counts["total"]
        True
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "non_trainable": total - trainable,
    }


# ---------------------------------------------------------------------------
# Résumé de modèle
# ---------------------------------------------------------------------------


def log_model_summary(
    model: nn.Module,
    input_shape: tuple[int, ...],
    logger: Logger,
) -> None:
    """Logge un résumé du modèle via torchinfo (si installé).

    Tente d'utiliser ``torchinfo.summary`` pour un résumé détaillé couche par
    couche. Si torchinfo n'est pas installé, repli sur un résumé minimal via
    :func:`count_parameters`.

    Args:
        model: Modèle PyTorch à résumer.
        input_shape: Forme d'entrée *sans* la dimension batch
            (ex. ``(30,)`` pour un vecteur de 30 features tabulaires).
        logger: Logger utilisé pour écrire le résumé.

    Examples:
        >>> import torch.nn as nn, logging
        >>> m = nn.Linear(4, 2)
        >>> log = get_logger("test_summary", level=logging.DEBUG)
        >>> log_model_summary(m, (4,), log)  # ne lève pas d'exception
    """
    try:
        from torchinfo import summary  # noqa: PLC0415

        torchinfo_str = str(summary(model, input_size=(1, *input_shape), verbose=0))
        logger.info("Résumé torchinfo :\n%s", torchinfo_str)
    except ImportError:
        params = count_parameters(model)
        logger.info(
            "torchinfo non installé — résumé minimal | modèle=%s | "
            "total=%d  trainable=%d  gelés=%d",
            model.__class__.__name__,
            params["total"],
            params["trainable"],
            params["non_trainable"],
        )


# ---------------------------------------------------------------------------
# Timer
# ---------------------------------------------------------------------------


class Timer:
    """Context manager qui mesure le temps d'exécution d'un bloc de code.

    Enregistre la durée dans l'attribut :attr:`elapsed` (secondes) et la
    logge via *logger* si fourni, sinon via ``print``.

    Args:
        name: Libellé du bloc chronométré (affiché dans le log).
        logger: Logger optionnel. Si ``None``, utilise ``print``.

    Attributes:
        elapsed: Durée mesurée en secondes (0.0 avant la sortie du contexte).

    Examples:
        >>> import time
        >>> with Timer("pause test") as t:
        ...     time.sleep(0.01)
        >>> t.elapsed >= 0.01
        True

        >>> logger = get_logger("timer_test")
        >>> with Timer("with logger", logger=logger) as t:
        ...     _ = sum(range(10_000))
        >>> t.elapsed > 0
        True
    """

    def __init__(self, name: str = "bloc", logger: Logger | None = None) -> None:
        self.name = name
        self.logger = logger
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.elapsed = time.perf_counter() - self._start
        msg = f"[Timer] {self.name} : {self.elapsed:.4f}s"
        if self.logger is not None:
            self.logger.info(msg)
        else:
            print(msg)
