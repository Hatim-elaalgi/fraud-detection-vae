"""Entraînement du Variational Autoencoder avec KL annealing, early stopping et MLflow.

Usage::

    py -m src.training.train_vae                         # config par défaut
    py -m src.training.train_vae --config configs/vae.yaml

Pipeline
--------
1. Charge ``default.yaml`` + ``vae.yaml`` (deep-merge).
2. Lit les parquets Phase 02 (``train.parquet``, ``val.parquet``) en ne gardant
   que les transactions normales (one-class learning, ``Class == 0``).
3. Entraîne le VAE (Adam + KL annealing + gradient clipping) en loggant
   chaque epoch dans MLflow (expérience ``fraud-detection/vae``).
4. Sauvegarde le meilleur modèle (val recon loss) dans
   ``checkpoints/vae/model.pth`` et l'historique dans
   ``checkpoints/vae/history.json``.

KL Annealing
------------
β croit linéairement de 0 à ``beta_max`` sur ``warmup_epochs`` epochs, puis
reste constant.  Objectif : éviter le posterior collapse en début d'entraînement
(Bowman et al. 2015).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ── Résolution racine du projet ──────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_ROOT = next(p for p in [_HERE, *_HERE.parents] if (p / "pyproject.toml").exists())
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models.vae import VAE, vae_loss  # noqa: E402
from src.utils.io import save_json        # noqa: E402
from src.utils.setup import get_device, get_logger, set_seed  # noqa: E402

_logger = get_logger("training.vae")

# Colonnes features CCF pré-scalées — identiques à CCF_FEATURE_COLS du notebook 06.
_CCF_FEATURE_COLS: list[str] = (
    [f"V{i}" for i in range(1, 29)]
    + ["Amount_log", "Hour", "Hour_sin", "Hour_cos"]
)


# ---------------------------------------------------------------------------
# Utilitaires de configuration
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict) -> dict:
    """Fusionne deux dicts de configuration de manière récursive.

    Les valeurs de *override* prennent le dessus sur *base*.  Les sous-dicts
    sont fusionnés récursivement ; les scalaires et listes sont remplacés.

    Args:
        base: Dictionnaire de référence (default.yaml).
        override: Dictionnaire surchargeant *base* (vae.yaml).

    Returns:
        Nouveau dictionnaire fusionné.

    Example:
        >>> _deep_merge({"a": 1, "b": {"x": 2}}, {"b": {"y": 3}})
        {'a': 1, 'b': {'x': 2, 'y': 3}}
    """
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _load_config(vae_path: Path) -> dict:
    """Charge et fusionne default.yaml + vae.yaml.

    Args:
        vae_path: Chemin vers ``configs/vae.yaml``.

    Returns:
        Dictionnaire de configuration fusionné.

    Raises:
        FileNotFoundError: Si l'un des fichiers est introuvable.
    """
    default_path = vae_path.parent / "default.yaml"

    def _read(p: Path) -> dict:
        if not p.exists():
            raise FileNotFoundError(f"Config introuvable : {p}")
        with p.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    return _deep_merge(_read(default_path), _read(vae_path))


# ---------------------------------------------------------------------------
# Chargement des données
# ---------------------------------------------------------------------------


def _build_loader(
    processed_dir: Path,
    split: str,
    feature_cols: list[str],
    label_col: str,
    batch_size: int,
    *,
    shuffle: bool,
    normal_only: bool = True,
    pin_memory: bool = False,
) -> tuple[DataLoader, int]:
    """Charge un parquet Phase 02 et construit un DataLoader PyTorch.

    Args:
        processed_dir: Répertoire contenant les parquets.
        split: ``"train"``, ``"val"`` ou ``"test"``.
        feature_cols: Colonnes à utiliser comme features.
        label_col: Colonne de label (0 = normal, 1 = fraude).
        batch_size: Taille des mini-batchs.
        shuffle: Mélange à chaque epoch (``True`` pour train).
        normal_only: Si ``True``, filtre pour ne garder que les transactions
            normales (``label_col == 0``), cohérent avec le one-class learning.
        pin_memory: Active le pinned memory pour le transfert CPU→GPU.

    Returns:
        Tuple ``(loader, n_samples)`` :

        - ``loader``    : DataLoader prêt à l'emploi.
        - ``n_samples`` : Nombre d'échantillons après filtre.

    Raises:
        FileNotFoundError: Si le parquet n'existe pas.
        KeyError: Si des colonnes sont absentes du parquet.
    """
    path = processed_dir / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Parquet introuvable : {path}\n"
            "Exécutez d'abord notebooks/06_preprocessing_pipeline.ipynb."
        )
    df = pd.read_parquet(path)
    missing = [c for c in feature_cols + [label_col] if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes absentes de {path.name} : {missing}")
    if normal_only:
        df = df[df[label_col] == 0]
    X = torch.tensor(df[feature_cols].to_numpy(dtype=np.float32))
    loader = DataLoader(
        TensorDataset(X),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=0,      # 0 = processus principal (compatible Windows + torch)
        pin_memory=pin_memory,
    )
    return loader, len(df)


# ---------------------------------------------------------------------------
# KL Annealing
# ---------------------------------------------------------------------------


def kl_annealing_schedule(epoch: int, warmup_epochs: int = 10) -> float:
    """Calcule le coefficient β de pondération KL pour l'epoch courante.

    Implémente un warm-up linéaire : β croit de 0 à 1 sur ``warmup_epochs``
    epochs, puis reste constant à 1.  Objectif : éviter le posterior collapse
    en début d'entraînement (Bowman et al. 2015, Chen et al. 2016).

    Formule : ``β(epoch) = min(epoch / warmup_epochs, 1.0)``

    À l'epoch 0, β=0 → la loss est uniquement reconstruction (pas de KL).
    À partir de l'epoch ``warmup_epochs``, β=1 → ELBO complet (VAE standard).

    Args:
        epoch: Indice de l'epoch courant (0-indexé).
        warmup_epochs: Nombre d'epochs de warm-up avant β=1.
            Configuré via ``configs/vae.yaml::training.warmup_epochs``.

    Returns:
        Coefficient β ∈ [0.0, 1.0].

    Example:
        >>> kl_annealing_schedule(0, warmup_epochs=10)
        0.0
        >>> kl_annealing_schedule(5, warmup_epochs=10)
        0.5
        >>> kl_annealing_schedule(10, warmup_epochs=10)
        1.0
        >>> kl_annealing_schedule(99, warmup_epochs=10)
        1.0
    """
    if warmup_epochs <= 0:
        return 1.0
    return min(epoch / warmup_epochs, 1.0)


# ---------------------------------------------------------------------------
# Passes d'entraînement et de validation
# ---------------------------------------------------------------------------


def train_epoch(
    model: VAE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    warmup_epochs: int,
    device: torch.device,
    max_norm: float = 5.0,
    beta_max: float = 1.0,
) -> dict[str, float]:
    """Exécute une passe d'entraînement complète sur le DataLoader.

    Calcule β via :func:`kl_annealing_schedule`, effectue la passe avant,
    le backward et le gradient clipping avant chaque étape de l'optimiseur.
    Les losses sont moyennées sur le nombre d'échantillons (pondération par
    taille de batch pour éviter le biais du dernier batch partiel).

    Args:
        model: VAE à entraîner.
        loader: DataLoader sur les données normales du split train.
        optimizer: Optimiseur (Adam).
        epoch: Indice de l'epoch courant (0-indexé), utilisé pour le calcul
            de β par :func:`kl_annealing_schedule`.
        warmup_epochs: Nombre d'epochs de warm-up KL.
        device: Device cible (``"cuda"`` ou ``"cpu"``).
        max_norm: Norme maximale pour le gradient clipping.
            Configuré via ``configs/vae.yaml::training.grad_clip_norm``.
        beta_max: Valeur maximale de β après la fin du warm-up.
            Configuré via ``configs/vae.yaml::model.beta``.

    Returns:
        Dict avec les métriques moyennées sur tous les échantillons :

        - ``"total"`` : loss ELBO totale (recon + β·kl).
        - ``"recon"`` : loss de reconstruction MSE seule.
        - ``"kl"``    : divergence KL seule (avant pondération β).
        - ``"beta"``  : valeur de β utilisée pour cette epoch.
    """
    model.train()
    beta = kl_annealing_schedule(epoch, warmup_epochs) * beta_max

    total_sum = recon_sum = kl_sum = 0.0
    n_total = 0

    for (x_batch,) in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        n = x_batch.size(0)

        optimizer.zero_grad()
        x_hat, mu, logvar = model(x_batch)
        loss, recon, kl = vae_loss(x_batch, x_hat, mu, logvar, beta=beta)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        optimizer.step()

        total_sum += loss.item() * n
        recon_sum += recon.item() * n
        kl_sum += kl.item() * n
        n_total += n

    return {
        "total": total_sum / n_total,
        "recon": recon_sum / n_total,
        "kl": kl_sum / n_total,
        "beta": beta,
    }


def validate_epoch(
    model: VAE,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Exécute une passe de validation sans mise à jour des poids.

    Évalue le VAE sur le split val (normal-only, cohérent avec l'entraînement).
    Utilise β=1.0 pour une métrique stable et comparable entre les epochs,
    indépendamment de l'annealing.  La loss de reconstruction (clé ``"recon"``)
    est utilisée par l'early stopping et le scheduler.

    Args:
        model: VAE à évaluer.
        loader: DataLoader sur les données normales du split val.
        device: Device cible.

    Returns:
        Dict avec les métriques moyennées :

        - ``"total"`` : ELBO négatif avec β=1.0.
        - ``"recon"`` : loss de reconstruction MSE (métrique de sélection).
        - ``"kl"``    : divergence KL moyenne.
    """
    model.eval()
    total_sum = recon_sum = kl_sum = 0.0
    n_total = 0

    with torch.no_grad():
        for (x_batch,) in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            n = x_batch.size(0)
            x_hat, mu, logvar = model(x_batch)
            loss, recon, kl = vae_loss(x_batch, x_hat, mu, logvar, beta=1.0)
            total_sum += loss.item() * n
            recon_sum += recon.item() * n
            kl_sum += kl.item() * n
            n_total += n

    return {
        "total": total_sum / n_total,
        "recon": recon_sum / n_total,
        "kl": kl_sum / n_total,
    }


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------


class EarlyStopping:
    """Arrête l'entraînement si la loss de validation ne s'améliore plus.

    Surveille la loss de reconstruction val (``val_recon_loss``) et déclenche
    le callback ``on_checkpoint`` à chaque nouveau meilleur score, permettant
    de sauvegarder le modèle *au moment* de l'amélioration plutôt qu'en fin
    d'entraînement.

    Args:
        patience: Nombre d'epochs consécutives sans amélioration tolérées
            avant arrêt.
            Configuré via ``configs/vae.yaml::training.early_stopping_patience``.
        on_checkpoint: Callback ``(model: VAE) -> None`` appelé quand un
            nouveau meilleur checkpoint est trouvé.
        min_delta: Amélioration minimale pour réinitialiser le compteur de
            patience (insensibilité aux fluctuations numériques infimes).

    Attributes:
        best_loss: Meilleure val_recon_loss observée (``float("inf")`` avant
            le premier appel à :meth:`step`).
        best_epoch: Indice de l'epoch du meilleur checkpoint (0-indexé).
        counter: Nombre d'epochs consécutives sans amélioration.

    Example:
        >>> es = EarlyStopping(patience=3)
        >>> es.step(1.0, model, epoch=0)   # amélioration → False (continue)
        False
        >>> es.step(1.1, model, epoch=1)   # counter=1 → False
        False
        >>> es.step(1.2, model, epoch=2)   # counter=2 → False
        False
        >>> es.step(1.3, model, epoch=3)   # counter=3 == patience → True (stop)
        True
    """

    def __init__(
        self,
        patience: int = 15,
        on_checkpoint: Callable[[VAE], None] | None = None,
        min_delta: float = 0.0,
    ) -> None:
        self.patience = patience
        self.on_checkpoint = on_checkpoint
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.best_epoch: int = 0
        self.counter: int = 0

    def step(self, val_recon_loss: float, model: VAE, epoch: int) -> bool:
        """Met à jour l'état interne et décide d'arrêter ou non.

        Args:
            val_recon_loss: Loss de reconstruction sur le split val à cette
                epoch.  Valeur à minimiser.
            model: Modèle courant — passé au callback si amélioration.
            epoch: Indice de l'epoch courant (pour enregistrer ``best_epoch``).

        Returns:
            ``True`` si l'entraînement doit s'arrêter (patience dépassée),
            ``False`` sinon.
        """
        if val_recon_loss < self.best_loss - self.min_delta:
            self.best_loss = val_recon_loss
            self.best_epoch = epoch
            self.counter = 0
            if self.on_checkpoint is not None:
                self.on_checkpoint(model)
        else:
            self.counter += 1

        return self.counter >= self.patience


# ---------------------------------------------------------------------------
# Fonction principale d'entraînement
# ---------------------------------------------------------------------------


def train_vae(config: dict) -> dict[str, Any]:
    """Entraîne le VAE et sauvegarde le meilleur modèle.

    Pipeline complet :

    1. Initialise les seeds et le device (CUDA si disponible).
    2. Charge les parquets Phase 02 (train + val, normal-only).
    3. Construit le VAE, l'optimiseur Adam et le scheduler
       ``ReduceLROnPlateau``.
    4. Boucle d'entraînement avec :

       * KL annealing linéaire (β : 0 → ``beta_max`` sur ``warmup_epochs``).
       * Gradient clipping (``max_norm``).
       * Early stopping sur la loss de reconstruction val.
       * Logging MLflow par epoch.

    5. Sauvegarde :

       * ``checkpoints/vae/model.pth``    — meilleur modèle (torch checkpoint).
       * ``checkpoints/vae/history.json`` — historique des métriques par epoch.

    Args:
        config: Dictionnaire de configuration fusionné (default.yaml +
            vae.yaml).  Clés principales utilisées :

            - ``seed``      : Graine globale.
            - ``model``     : ``latent_dim``, ``h1``, ``h2``, ``beta``.
            - ``training``  : ``epochs``, ``batch_size``, ``learning_rate``,
              ``weight_decay``, ``warmup_epochs``,
              ``early_stopping_patience``, ``grad_clip_norm``.
            - ``mlflow``    : ``experiment_name``, ``tracking_uri``.

    Returns:
        Dict de résumé :

        - ``"best_val_recon_loss"`` : Meilleure loss de reconstruction val.
        - ``"best_epoch"``          : Indice de l'epoch du meilleur checkpoint.
        - ``"total_epochs_run"``    : Nombre d'epochs réellement exécutées.
        - ``"total_train_time_s"``  : Durée totale en secondes.
        - ``"mlflow_run_id"``       : Identifiant MLflow du run.
        - ``"checkpoint_path"``     : Chemin absolu du ``model.pth``.
        - ``"history_path"``        : Chemin absolu du ``history.json``.

    Raises:
        FileNotFoundError: Si les parquets Phase 02 sont introuvables.
        KeyError: Si des colonnes features sont absentes des parquets.
    """
    # ── Config ────────────────────────────────────────────────────────────────
    seed: int = config.get("seed", 42)
    set_seed(seed)
    device = get_device()

    paths_cfg    = config.get("paths", {})
    model_cfg    = config.get("model", {})
    training_cfg = config.get("training", {})
    mlflow_cfg   = config.get("mlflow", {})
    dataset_cfg  = config.get("dataset", {})

    processed_dir = _ROOT / paths_cfg.get("data_processed", "data/processed") / "kaggle"
    ckpt_dir      = _ROOT / paths_cfg.get("checkpoints", "checkpoints") / "vae"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path    = ckpt_dir / "model.pth"
    history_path = ckpt_dir / "history.json"
    label_col: str = dataset_cfg.get("target_column", "Class")

    # Hyperparamètres — valeurs par défaut cohérentes avec les specs
    max_epochs: int    = int(training_cfg.get("epochs", 200))
    batch_size: int    = int(training_cfg.get("batch_size", 256))
    lr: float          = float(training_cfg.get("learning_rate", 1e-3))
    weight_decay: float = float(training_cfg.get("weight_decay", 1e-5))
    warmup_epochs: int  = int(training_cfg.get("warmup_epochs", 10))
    patience_es: int    = int(training_cfg.get("early_stopping_patience", 15))
    max_norm: float     = float(training_cfg.get("grad_clip_norm", 5.0))

    latent_dim: int = int(model_cfg.get("latent_dim", 8))
    h1: int         = int(model_cfg.get("h1", 64))
    h2: int         = int(model_cfg.get("h2", 32))
    beta_max: float = float(model_cfg.get("beta", 1.0))

    # ── DataLoaders (normal-only) ─────────────────────────────────────────────
    pin = device.type == "cuda"
    train_loader, n_train = _build_loader(
        processed_dir, "train", _CCF_FEATURE_COLS, label_col,
        batch_size, shuffle=True, normal_only=True, pin_memory=pin,
    )
    val_loader, n_val = _build_loader(
        processed_dir, "val", _CCF_FEATURE_COLS, label_col,
        batch_size, shuffle=False, normal_only=True, pin_memory=pin,
    )
    input_dim = len(_CCF_FEATURE_COLS)

    _logger.info(
        "Données chargées (normal-only) — train : %d | val : %d | features : %d",
        n_train, n_val, input_dim,
    )

    # ── Modèle ────────────────────────────────────────────────────────────────
    model = VAE(input_dim=input_dim, latent_dim=latent_dim, h1=h1, h2=h2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    _logger.info(
        "VAE(%d → %d → %d → z=%d) | %d paramètres | device=%s",
        input_dim, h1, h2, latent_dim, n_params, device,
    )

    # ── Optimiseur et scheduler ───────────────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5, min_lr=1e-6,
    )

    # ── Callback de checkpoint ────────────────────────────────────────────────
    # model_kwargs permet de reconstruire l'architecture sans accéder au YAML.
    model_kwargs: dict[str, Any] = {
        "input_dim": input_dim,
        "latent_dim": latent_dim,
        "h1": h1,
        "h2": h2,
    }

    def _save_checkpoint(m: VAE) -> None:
        torch.save(
            {
                "model_state_dict": m.state_dict(),
                "model_kwargs": model_kwargs,
                "epoch": es.best_epoch,
                "best_val_recon_loss": es.best_loss,
            },
            ckpt_path,
        )
        _logger.info("  ↳ Checkpoint sauvegardé  val_recon=%.6f", es.best_loss)

    es = EarlyStopping(patience=patience_es, on_checkpoint=_save_checkpoint)

    # ── MLflow ────────────────────────────────────────────────────────────────
    experiment_name: str = mlflow_cfg.get("experiment_name", "fraud-detection/vae")
    _cfg_uri: str = mlflow_cfg.get("tracking_uri", "") or config.get(
        "logging", {}
    ).get("mlflow_tracking_uri", "")
    if _cfg_uri and not _cfg_uri.startswith("http"):
        mlflow.set_tracking_uri(_cfg_uri)
    mlflow.set_experiment(experiment_name)

    _logger.info("Experiment MLflow : %s", experiment_name)
    _logger.info("Tracking URI      : %s", mlflow.get_tracking_uri())

    # ── Boucle d'entraînement ─────────────────────────────────────────────────
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    with mlflow.start_run(run_name="vae_training") as run:
        mlflow.log_params({
            "input_dim": input_dim,
            "latent_dim": latent_dim,
            "h1": h1,
            "h2": h2,
            "beta_max": beta_max,
            "warmup_epochs": warmup_epochs,
            "max_epochs": max_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "grad_clip_norm": max_norm,
            "early_stopping_patience": patience_es,
            "n_train_normal": n_train,
            "n_val_normal": n_val,
            "n_params": n_params,
            "seed": seed,
            "device": str(device),
        })
        mlflow.set_tags({
            "model_type": "vae",
            "phase": "training",
            "dataset": dataset_cfg.get("name", "ccf"),
        })

        for epoch in range(max_epochs):
            train_m = train_epoch(
                model, train_loader, optimizer,
                epoch, warmup_epochs, device, max_norm, beta_max,
            )
            val_m = validate_epoch(model, val_loader, device)

            # Scheduler sur la reconstruction val (β=1.0 fixe → métrique stable)
            scheduler.step(val_m["recon"])
            current_lr = float(optimizer.param_groups[0]["lr"])

            # Log MLflow
            mlflow.log_metrics(
                {
                    "train_total_loss": train_m["total"],
                    "train_recon_loss": train_m["recon"],
                    "train_kl_loss": train_m["kl"],
                    "val_recon_loss": val_m["recon"],
                    "val_total_loss": val_m["total"],
                    "val_kl_loss": val_m["kl"],
                    "beta": train_m["beta"],
                    "lr": current_lr,
                },
                step=epoch,
            )

            epoch_record: dict[str, Any] = {
                "epoch": epoch,
                "train_total": round(train_m["total"], 6),
                "train_recon": round(train_m["recon"], 6),
                "train_kl": round(train_m["kl"], 6),
                "val_recon": round(val_m["recon"], 6),
                "val_total": round(val_m["total"], 6),
                "val_kl": round(val_m["kl"], 6),
                "beta": round(train_m["beta"], 4),
                "lr": current_lr,
            }
            history.append(epoch_record)

            _logger.info(
                "Epoch %3d/%d  β=%.2f  "
                "train[total=%.4f  recon=%.4f  kl=%.4f]  "
                "val[recon=%.4f]  lr=%.2e",
                epoch + 1, max_epochs, train_m["beta"],
                train_m["total"], train_m["recon"], train_m["kl"],
                val_m["recon"], current_lr,
            )

            if es.step(val_m["recon"], model, epoch):
                _logger.info(
                    "Early stopping à l'epoch %d — patience=%d épuisée",
                    epoch + 1, patience_es,
                )
                break

        # ── Fin de la boucle ──────────────────────────────────────────────────
        total_time = time.perf_counter() - t_start
        save_json(history, history_path)

        mlflow.log_metrics({
            "best_val_recon_loss": es.best_loss,
            "best_epoch": float(es.best_epoch),
            "total_train_time_s": round(total_time, 1),
        })
        mlflow.set_tag("status", "completed")

        try:
            mlflow.log_artifact(str(ckpt_path), artifact_path="model")
            mlflow.log_artifact(str(history_path), artifact_path="history")
        except Exception as exc:
            _logger.warning("log_artifact ignoré (serveur distant non dispo?) : %s", exc)

        run_id: str = run.info.run_id

    summary: dict[str, Any] = {
        "best_val_recon_loss": round(es.best_loss, 6),
        "best_epoch": es.best_epoch,
        "total_epochs_run": len(history),
        "total_train_time_s": round(total_time, 1),
        "mlflow_run_id": run_id,
        "checkpoint_path": str(ckpt_path),
        "history_path": str(history_path),
    }

    _logger.info("=" * 64)
    _logger.info("Entraînement VAE terminé")
    _logger.info("  Meilleur val_recon : %.6f (epoch %d)", es.best_loss, es.best_epoch + 1)
    _logger.info("  Durée totale       : %.1f s", total_time)
    _logger.info("  Checkpoint         : %s", ckpt_path)
    _logger.info("  History            : %s", history_path)
    _logger.info("  MLflow run ID      : %s", run_id)
    _logger.info("=" * 64)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée CLI pour l'entraînement du VAE.

    Étapes :

    1. Parse ``--config`` (défaut : ``configs/vae.yaml``).
    2. Fusionne ``default.yaml`` + ``vae.yaml`` via :func:`_load_config`.
    3. Appelle :func:`train_vae` avec la config fusionnée.
    4. Affiche un résumé console et retourne le code de sortie.

    Args:
        argv: Arguments CLI (``None`` → ``sys.argv``).

    Returns:
        Code de retour : ``0`` = succès, ``1`` = erreur.
    """
    parser = argparse.ArgumentParser(
        description="Entraînement du Variational Autoencoder avec MLflow.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "configs" / "vae.yaml",
        help="Chemin vers configs/vae.yaml.",
    )
    args = parser.parse_args(argv)

    try:
        cfg = _load_config(args.config)
    except FileNotFoundError as exc:
        _logger.error("%s", exc)
        return 1

    _logger.info("Config chargée depuis %s", args.config)

    try:
        summary = train_vae(cfg)
    except (FileNotFoundError, KeyError) as exc:
        _logger.error("Erreur données : %s", exc)
        return 1
    except Exception as exc:
        _logger.exception("Erreur inattendue : %s", exc)
        return 1

    print("\n=== Résumé entraînement VAE ===")
    for key, val in summary.items():
        print(f"  {key:<28} {val}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
