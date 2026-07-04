"""Entraînement du LSTM-Autoencoder avec early stopping et MLflow.

Usage::

    py -m src.training.train_lstm_ae                              # config par défaut
    py -m src.training.train_lstm_ae --config configs/lstm_ae.yaml

Pipeline
--------
1. Charge ``default.yaml`` + ``lstm_ae.yaml`` (deep-merge).
2. Lit les parquets Phase 02 (``train.parquet``, ``val.parquet``) en ne gardant
   que les transactions normales (one-class learning, ``Class == 0``).
3. Construit des séquences par fenêtre glissante (``seq_len``, ``stride``)
   sur les transactions triées par temps.
4. Entraîne le LSTM-AE (Adam + gradient clipping + masked_mse_loss) en loggant
   chaque epoch dans MLflow (expérience ``fraud-detection/lstm-ae``).
   Log également ``avg_real_steps`` pour vérifier que le padding ne domine
   pas l'entraînement.
5. Sauvegarde :

   * ``checkpoints/lstm_ae/model.pth``    — meilleur modèle (val loss).
   * ``checkpoints/lstm_ae/history.json`` — historique des métriques.

Fenêtre glissante (CCF)
-----------------------
CCF n'a pas de séquences naturelles par utilisateur (features PCA anonymisées).
On crée des fenêtres glissantes de longueur ``seq_len`` sur l'ensemble des
transactions normales triées par ``Time``.  Toutes les fenêtres ont la même
longueur → mask = tout-uns → ``avg_real_steps == seq_len``.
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

from src.models.lstm_ae import LSTMAutoencoder, masked_mse_loss  # noqa: E402
from src.utils.io import save_json                                 # noqa: E402
from src.utils.setup import get_device, get_logger, set_seed       # noqa: E402

_logger = get_logger("training.lstm_ae")

# Colonnes features CCF pré-scalées — identiques à celles du VAE et de l'IForest.
_CCF_FEATURE_COLS: list[str] = (
    [f"V{i}" for i in range(1, 29)]
    + ["Amount_log", "Hour", "Hour_sin", "Hour_cos"]
)


# ---------------------------------------------------------------------------
# Utilitaires de configuration (même patron que train_vae.py)
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict) -> dict:
    """Fusionne deux dicts de configuration de manière récursive.

    Args:
        base: Dictionnaire de référence (default.yaml).
        override: Dictionnaire surchargeant *base* (lstm_ae.yaml).

    Returns:
        Nouveau dictionnaire fusionné ; *override* gagne sur *base*.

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


def _load_config(lstm_path: Path) -> dict:
    """Charge et fusionne default.yaml + lstm_ae.yaml.

    Args:
        lstm_path: Chemin vers ``configs/lstm_ae.yaml``.

    Returns:
        Dictionnaire de configuration fusionné.

    Raises:
        FileNotFoundError: Si l'un des fichiers est introuvable.
    """
    default_path = lstm_path.parent / "default.yaml"

    def _read(p: Path) -> dict:
        if not p.exists():
            raise FileNotFoundError(f"Config introuvable : {p}")
        with p.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    return _deep_merge(_read(default_path), _read(lstm_path))


# ---------------------------------------------------------------------------
# Construction des séquences et du DataLoader
# ---------------------------------------------------------------------------


def _build_sequence_loader(
    processed_dir: Path,
    split: str,
    feature_cols: list[str],
    label_col: str,
    seq_len: int,
    stride: int,
    batch_size: int,
    *,
    shuffle: bool,
    normal_only: bool = True,
    pin_memory: bool = False,
) -> tuple[DataLoader, int, float]:
    """Charge un parquet Phase 02 et construit un DataLoader de séquences.

    Stratégie fenêtre glissante : les transactions normales triées par
    ``Time`` (ou par indice si la colonne est absente) sont découpées en
    fenêtres de longueur fixe ``seq_len`` avec un pas de ``stride``.
    Toutes les fenêtres sont complètes → mask = tout-uns pour CCF.

    Args:
        processed_dir: Répertoire contenant les parquets Phase 02.
        split: ``"train"``, ``"val"`` ou ``"test"``.
        feature_cols: Colonnes à utiliser comme features (D).
        label_col: Colonne de label (0 = normal, 1 = fraude).
        seq_len: Longueur T de la fenêtre glissante.
        stride: Pas entre deux fenêtres consécutives.
        batch_size: Taille des mini-batchs.
        shuffle: Mélange à chaque epoch (``True`` pour le split train).
        normal_only: Filtre pour ne garder que les transactions normales.
        pin_memory: Pinned memory pour le transfert CPU → GPU.

    Returns:
        Tuple ``(loader, n_sequences, mean_real_steps)`` :

        - ``loader``         : DataLoader de tenseurs ``(seq, mask)``.
        - ``n_sequences``    : Nombre de séquences construites.
        - ``mean_real_steps``: Nombre moyen de pas de temps réels par séquence
          (= ``seq_len`` pour CCF avec fenêtres complètes).

    Raises:
        FileNotFoundError: Si le parquet est introuvable.
        KeyError: Si des colonnes features sont absentes.
        ValueError: Si le dataset est trop petit pour construire une séquence.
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
        df = df[df[label_col] == 0].reset_index(drop=True)

    # Tri chronologique : stabilise les fenêtres glissantes
    if "Time" in df.columns:
        df = df.sort_values("Time").reset_index(drop=True)

    X_all = df[feature_cols].to_numpy(dtype=np.float32)   # (N, D)
    n_rows = len(X_all)

    if n_rows < seq_len:
        raise ValueError(
            f"Trop peu de transactions ({n_rows}) pour seq_len={seq_len} "
            f"dans {path.name}."
        )

    # Fenêtres glissantes : indices de départ
    starts = range(0, n_rows - seq_len + 1, stride)
    seqs   = np.stack([X_all[s : s + seq_len] for s in starts])   # (N_seq, T, D)
    masks  = np.ones((len(seqs), seq_len), dtype=np.float32)       # tout-uns (pas de padding)

    X_t    = torch.from_numpy(seqs)    # (N_seq, T, D)
    mask_t = torch.from_numpy(masks)   # (N_seq, T)

    loader = DataLoader(
        TensorDataset(X_t, mask_t),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=0,      # 0 = processus principal (compatible Windows + torch)
        pin_memory=pin_memory,
    )

    mean_real_steps = float(mask_t.sum(dim=1).mean().item())
    return loader, len(seqs), mean_real_steps


# ---------------------------------------------------------------------------
# Passes d'entraînement et de validation
# ---------------------------------------------------------------------------


def train_epoch(
    model: LSTMAutoencoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_norm: float = 5.0,
) -> dict[str, float]:
    """Exécute une passe d'entraînement complète sur le DataLoader.

    Calcule la ``masked_mse_loss`` (ignore le padding), effectue le backward
    et le gradient clipping avant chaque étape de l'optimiseur.
    Les losses et le nombre moyen de pas de temps réels sont moyennés sur
    l'ensemble des séquences de l'epoch.

    Args:
        model: LSTM-AE à entraîner.
        loader: DataLoader fournissant des tuples ``(x_seq, mask)``.
        optimizer: Optimiseur (Adam).
        device: Device cible (``"cuda"`` ou ``"cpu"``).
        max_norm: Norme maximale pour le gradient clipping.

    Returns:
        Dict de métriques moyennées sur l'epoch :

        - ``"loss"``           : MSE masquée moyenne par pas de temps réel.
        - ``"avg_real_steps"``: Nombre moyen de pas de temps réels par séquence
          dans ce loader.  Permet de vérifier que le padding ne domine pas
          l'entraînement (valeur idéale ≈ ``seq_len``).
    """
    model.train()
    loss_sum       = 0.0
    real_steps_sum = 0.0
    n_seqs         = 0

    for x_batch, mask_batch in loader:
        x_batch    = x_batch.to(device, non_blocking=True)
        mask_batch = mask_batch.to(device, non_blocking=True)
        n          = x_batch.size(0)

        optimizer.zero_grad()
        x_hat = model(x_batch, mask_batch)
        loss  = masked_mse_loss(x_batch, x_hat, mask_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        optimizer.step()

        loss_sum       += loss.item() * n
        real_steps_sum += mask_batch.sum(dim=1).sum().item()   # pas réels dans ce batch
        n_seqs         += n

    return {
        "loss":            loss_sum / n_seqs,
        "avg_real_steps":  real_steps_sum / n_seqs,
    }


def validate_epoch(
    model: LSTMAutoencoder,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Exécute une passe de validation sans mise à jour des poids.

    Évalue le LSTM-AE sur le split val (normal-only).
    La ``masked_mse_loss`` est la métrique de sélection pour l'early stopping
    et le scheduler.

    Args:
        model: LSTM-AE à évaluer.
        loader: DataLoader fournissant des tuples ``(x_seq, mask)``.
        device: Device cible.

    Returns:
        Dict de métriques moyennées :

        - ``"loss"``          : MSE masquée val (métrique de sélection).
        - ``"avg_real_steps"``: Nombre moyen de pas de temps réels par séquence.
    """
    model.eval()
    loss_sum       = 0.0
    real_steps_sum = 0.0
    n_seqs         = 0

    with torch.no_grad():
        for x_batch, mask_batch in loader:
            x_batch    = x_batch.to(device, non_blocking=True)
            mask_batch = mask_batch.to(device, non_blocking=True)
            n          = x_batch.size(0)

            x_hat = model(x_batch, mask_batch)
            loss  = masked_mse_loss(x_batch, x_hat, mask_batch)

            loss_sum       += loss.item() * n
            real_steps_sum += mask_batch.sum(dim=1).sum().item()
            n_seqs         += n

    return {
        "loss":           loss_sum / n_seqs,
        "avg_real_steps": real_steps_sum / n_seqs,
    }


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------


class EarlyStopping:
    """Arrête l'entraînement si la val loss ne s'améliore plus.

    Surveille la ``masked_mse_loss`` de validation et déclenche le callback
    ``on_checkpoint`` à chaque nouveau meilleur score.

    Args:
        patience: Epochs consécutives sans amélioration tolérées avant arrêt.
        on_checkpoint: Callback ``(model: LSTMAutoencoder) -> None`` appelé
            quand un nouveau meilleur checkpoint est trouvé.
        min_delta: Amélioration minimale pour réinitialiser le compteur.

    Attributes:
        best_loss:  Meilleure val loss observée.
        best_epoch: Indice (0-indexé) de l'epoch du meilleur checkpoint.
        counter:    Epochs consécutives sans amélioration.

    Example:
        >>> es = EarlyStopping(patience=3)
        >>> es.step(1.0, model, epoch=0)   # amélioration → False
        False
        >>> es.step(1.5, model, epoch=1)   # pas d'amélioration → counter=1
        False
        >>> es.step(1.6, model, epoch=2)   # counter=2 → False
        False
        >>> es.step(1.7, model, epoch=3)   # counter=3 == patience → True (stop)
        True
    """

    def __init__(
        self,
        patience: int = 10,
        on_checkpoint: Callable[[LSTMAutoencoder], None] | None = None,
        min_delta: float = 0.0,
    ) -> None:
        self.patience      = patience
        self.on_checkpoint = on_checkpoint
        self.min_delta     = min_delta
        self.best_loss:  float = float("inf")
        self.best_epoch: int   = 0
        self.counter:    int   = 0

    def step(self, val_loss: float, model: LSTMAutoencoder, epoch: int) -> bool:
        """Met à jour l'état et retourne ``True`` si l'entraînement doit s'arrêter.

        Args:
            val_loss: Val loss courante (à minimiser).
            model:    Modèle courant, passé au callback si amélioration.
            epoch:    Indice de l'epoch courant (0-indexé).

        Returns:
            ``True`` si ``counter >= patience`` (arrêt), ``False`` sinon.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.best_epoch = epoch
            self.counter    = 0
            if self.on_checkpoint is not None:
                self.on_checkpoint(model)
        else:
            self.counter += 1

        return self.counter >= self.patience


# ---------------------------------------------------------------------------
# Fonction principale d'entraînement
# ---------------------------------------------------------------------------


def train_lstm_ae(config: dict) -> dict[str, Any]:
    """Entraîne le LSTM-AE et sauvegarde le meilleur modèle.

    Pipeline complet :

    1. Initialise les seeds et le device (CUDA si disponible).
    2. Construit les DataLoaders de séquences glissantes normales
       (``split="train"`` et ``split="val"``, ``normal_only=True``).
    3. Instancie le :class:`~src.models.lstm_ae.LSTMAutoencoder`.
    4. Boucle d'entraînement avec :

       * ``masked_mse_loss`` (ignore le padding).
       * Gradient clipping (``max_norm``).
       * ``ReduceLROnPlateau`` sur la val loss.
       * Early stopping (patience configurable).
       * Logging MLflow par epoch, dont ``avg_real_steps`` pour vérifier
         que le padding ne domine pas.

    5. Sauvegarde :

       * ``checkpoints/lstm_ae/model.pth``    — meilleur modèle (torch checkpoint).
       * ``checkpoints/lstm_ae/history.json`` — historique des métriques par epoch.

    Args:
        config: Dictionnaire de configuration fusionné (default.yaml +
            lstm_ae.yaml).  Clés principales utilisées :

            - ``seed``       : Graine globale.
            - ``model``      : ``input_size``, ``hidden_size``, ``latent_dim``,
              ``num_layers``, ``dropout``.
            - ``sequence``   : ``length``, ``stride``.
            - ``training``   : ``epochs``, ``batch_size``, ``learning_rate``,
              ``weight_decay``, ``grad_clip_norm``, ``early_stopping_patience``.
            - ``mlflow``     : ``experiment_name``, ``tracking_uri``.

    Returns:
        Dict de résumé :

        - ``"best_val_loss"``     : Meilleure val loss (masked MSE).
        - ``"best_epoch"``        : Indice de l'epoch du meilleur checkpoint.
        - ``"total_epochs_run"``  : Nombre d'epochs réellement exécutées.
        - ``"total_train_time_s"``: Durée totale en secondes.
        - ``"mlflow_run_id"``     : Identifiant MLflow du run.
        - ``"checkpoint_path"``   : Chemin absolu du ``model.pth``.
        - ``"history_path"``      : Chemin absolu du ``history.json``.

    Raises:
        FileNotFoundError: Si les parquets Phase 02 sont introuvables.
        KeyError: Si des colonnes features sont absentes des parquets.
        ValueError: Si le dataset est trop petit pour la seq_len demandée.
    """
    # ── Config ────────────────────────────────────────────────────────────────
    seed: int = config.get("seed", 42)
    set_seed(seed)
    device = get_device()

    paths_cfg    = config.get("paths", {})
    model_cfg    = config.get("model", {})
    seq_cfg      = config.get("sequence", {})
    training_cfg = config.get("training", {})
    mlflow_cfg   = config.get("mlflow", {})
    dataset_cfg  = config.get("dataset", {})

    processed_dir = (
        _ROOT / paths_cfg.get("data_processed", "data/processed") / "kaggle"
    )
    ckpt_dir      = _ROOT / paths_cfg.get("checkpoints", "checkpoints") / "lstm_ae"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path    = ckpt_dir / "model.pth"
    history_path = ckpt_dir / "history.json"
    label_col: str = dataset_cfg.get("target_column", "Class")

    # Hyperparamètres séquence
    seq_len: int = int(seq_cfg.get("length", 10))
    stride:  int = int(seq_cfg.get("stride", 1))

    # Hyperparamètres entraînement
    max_epochs:   int   = int(training_cfg.get("epochs", 150))
    batch_size:   int   = int(training_cfg.get("batch_size", 128))
    lr:           float = float(training_cfg.get("learning_rate", 1e-3))
    weight_decay: float = float(training_cfg.get("weight_decay", 1e-5))
    patience_es:  int   = int(training_cfg.get("early_stopping_patience", 10))
    max_norm:     float = float(training_cfg.get("grad_clip_norm", 5.0))

    # Hyperparamètres modèle
    # Accepte hidden_size (nouveau) ou hidden_dim (ancien yaml) pour rétrocompatibilité
    hidden_size: int = int(model_cfg.get("hidden_size", model_cfg.get("hidden_dim", 64)))
    latent_dim:  int = int(model_cfg.get("latent_dim", 16))
    num_layers:  int = int(model_cfg.get("num_layers", 1))
    dropout:     float = float(model_cfg.get("dropout", 0.0))

    # ── DataLoaders (normal-only, séquences glissantes) ───────────────────────
    pin = device.type == "cuda"
    train_loader, n_train_seqs, train_mean_steps = _build_sequence_loader(
        processed_dir, "train", _CCF_FEATURE_COLS, label_col,
        seq_len, stride, batch_size,
        shuffle=True, normal_only=True, pin_memory=pin,
    )
    val_loader, n_val_seqs, val_mean_steps = _build_sequence_loader(
        processed_dir, "val", _CCF_FEATURE_COLS, label_col,
        seq_len, stride, batch_size,
        shuffle=False, normal_only=True, pin_memory=pin,
    )
    input_size = len(_CCF_FEATURE_COLS)

    _logger.info(
        "Séquences (normal-only, fenêtre glissante T=%d, stride=%d) : "
        "train=%d | val=%d | features=%d",
        seq_len, stride, n_train_seqs, n_val_seqs, input_size,
    )
    _logger.info(
        "Pas de temps réels moyens/séquence : train=%.1f | val=%.1f",
        train_mean_steps, val_mean_steps,
    )

    # ── Modèle ────────────────────────────────────────────────────────────────
    model = LSTMAutoencoder(
        input_size=input_size,
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    _logger.info(
        "LSTMAutoencoder(D=%d, H=%d, L=%d, layers=%d) | %d paramètres | device=%s",
        input_size, hidden_size, latent_dim, num_layers, n_params, device,
    )

    # ── Optimiseur et scheduler ───────────────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5, min_lr=1e-6,
    )

    # ── Callback de checkpoint ────────────────────────────────────────────────
    model_kwargs: dict[str, Any] = {
        "input_size":  input_size,
        "hidden_size": hidden_size,
        "latent_dim":  latent_dim,
        "num_layers":  num_layers,
        "dropout":     dropout,
    }

    def _save_checkpoint(m: LSTMAutoencoder) -> None:
        torch.save(
            {
                "model_state_dict":  m.state_dict(),
                "model_kwargs":      model_kwargs,
                "seq_len":           seq_len,
                "epoch":             es.best_epoch,
                "best_val_loss":     es.best_loss,
            },
            ckpt_path,
        )
        _logger.info("  ↳ Checkpoint sauvegardé  val_loss=%.6f", es.best_loss)

    es = EarlyStopping(patience=patience_es, on_checkpoint=_save_checkpoint)

    # ── MLflow ────────────────────────────────────────────────────────────────
    experiment_name: str = mlflow_cfg.get("experiment_name", "fraud-detection/lstm-ae")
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

    with mlflow.start_run(run_name="lstm_ae_training") as run:
        mlflow.log_params({
            "input_size":              input_size,
            "hidden_size":             hidden_size,
            "latent_dim":              latent_dim,
            "num_layers":              num_layers,
            "dropout":                 dropout,
            "seq_len":                 seq_len,
            "stride":                  stride,
            "max_epochs":              max_epochs,
            "batch_size":              batch_size,
            "lr":                      lr,
            "weight_decay":            weight_decay,
            "grad_clip_norm":          max_norm,
            "early_stopping_patience": patience_es,
            "n_train_seqs":            n_train_seqs,
            "n_val_seqs":              n_val_seqs,
            "n_params":                n_params,
            "seed":                    seed,
            "device":                  str(device),
        })
        mlflow.set_tags({
            "model_type": "lstm_ae",
            "phase":      "training",
            "dataset":    dataset_cfg.get("name", "ccf"),
        })

        for epoch in range(max_epochs):
            train_m = train_epoch(model, train_loader, optimizer, device, max_norm)
            val_m   = validate_epoch(model, val_loader, device)

            scheduler.step(val_m["loss"])
            current_lr = float(optimizer.param_groups[0]["lr"])

            mlflow.log_metrics(
                {
                    "train_loss":           train_m["loss"],
                    "val_loss":             val_m["loss"],
                    # Nombre moyen de pas réels/séquence — permet de détecter
                    # si le padding domine (valeur << seq_len = problème).
                    "train_avg_real_steps": train_m["avg_real_steps"],
                    "val_avg_real_steps":   val_m["avg_real_steps"],
                    "lr":                   current_lr,
                },
                step=epoch,
            )

            epoch_record: dict[str, Any] = {
                "epoch":                epoch,
                "train_loss":           round(train_m["loss"], 6),
                "val_loss":             round(val_m["loss"], 6),
                "train_avg_real_steps": round(train_m["avg_real_steps"], 2),
                "val_avg_real_steps":   round(val_m["avg_real_steps"], 2),
                "lr":                   current_lr,
            }
            history.append(epoch_record)

            _logger.info(
                "Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f  "
                "avg_steps=%.1f  lr=%.2e",
                epoch + 1, max_epochs,
                train_m["loss"], val_m["loss"],
                val_m["avg_real_steps"], current_lr,
            )

            if es.step(val_m["loss"], model, epoch):
                _logger.info(
                    "Early stopping à l'epoch %d — patience=%d épuisée",
                    epoch + 1, patience_es,
                )
                break

        # ── Fin de la boucle ──────────────────────────────────────────────────
        total_time = time.perf_counter() - t_start
        save_json(history, history_path)

        mlflow.log_metrics({
            "best_val_loss":      es.best_loss,
            "best_epoch":         float(es.best_epoch),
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
        "best_val_loss":      round(es.best_loss, 6),
        "best_epoch":         es.best_epoch,
        "total_epochs_run":   len(history),
        "total_train_time_s": round(total_time, 1),
        "mlflow_run_id":      run_id,
        "checkpoint_path":    str(ckpt_path),
        "history_path":       str(history_path),
    }

    _logger.info("=" * 64)
    _logger.info("Entraînement LSTM-AE terminé")
    _logger.info("  Meilleur val_loss : %.6f (epoch %d)", es.best_loss, es.best_epoch + 1)
    _logger.info("  Durée totale      : %.1f s", total_time)
    _logger.info("  Checkpoint        : %s", ckpt_path)
    _logger.info("  History           : %s", history_path)
    _logger.info("  MLflow run ID     : %s", run_id)
    _logger.info("=" * 64)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée CLI pour l'entraînement du LSTM-AE.

    Args:
        argv: Arguments CLI (``None`` → ``sys.argv``).

    Returns:
        Code de retour : ``0`` = succès, ``1`` = erreur.
    """
    parser = argparse.ArgumentParser(
        description="Entraînement du LSTM-Autoencoder avec MLflow.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "configs" / "lstm_ae.yaml",
        help="Chemin vers configs/lstm_ae.yaml.",
    )
    args = parser.parse_args(argv)

    try:
        cfg = _load_config(args.config)
    except FileNotFoundError as exc:
        _logger.error("%s", exc)
        return 1

    _logger.info("Config chargée depuis %s", args.config)

    try:
        summary = train_lstm_ae(cfg)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        _logger.error("Erreur données : %s", exc)
        return 1
    except Exception as exc:
        _logger.exception("Erreur inattendue : %s", exc)
        return 1

    print("\n=== Résumé entraînement LSTM-AE ===")
    for key, val in summary.items():
        print(f"  {key:<28} {val}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
