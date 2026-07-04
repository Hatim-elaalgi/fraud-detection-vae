"""LSTM-Autoencoder pour la détection d'anomalies séquentielles.

Architecture encoder-decoder symétrique avec goulot d'étranglement explicite
(Bottleneck) et reconstruction en ordre inversé (Srivastava et al. 2015).
Supporte les séquences de longueur variable via
``pack_padded_sequence`` / ``pad_packed_sequence``.

Pipeline
--------
::

    x  (B, T, D)
        │
    EncoderLSTM          ← pack_padded_sequence → LSTM → h_T (B, H)
        │
    Bottleneck           ← Linear(H→L) → Linear(L→H) → z (B, H)
        │
    DecoderLSTM          ← repeat(T) → LSTM → Linear → flip → x_hat (B, T, D)
        │
    masked_mse_loss / per_timestep_error

Symboles :  B = batch, T = seq_len, D = input_size, H = hidden_size, L = latent_dim.

Référence théorique : docs/02_models/03_lstm_ae_theory.md.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# ---------------------------------------------------------------------------
# Sous-modules
# ---------------------------------------------------------------------------


class EncoderLSTM(nn.Module):
    """Encodeur LSTM pour séquences de longueur variable.

    Lit ``x`` via un LSTM avec ``pack_padded_sequence`` pour ignorer
    efficacement le padding, puis retourne le dernier hidden state valide
    ``h_T`` (couche finale) de chaque séquence du batch.

    Args:
        input_size: Dimension des features par pas de temps (D).
        hidden_size: Dimension de l'état caché LSTM (H). Défaut : 64.
        num_layers: Nombre de couches LSTM empilées. Défaut : 1.
        dropout: Dropout inter-couches (ignoré si ``num_layers == 1``).

    Example:
        >>> enc = EncoderLSTM(input_size=32, hidden_size=64)
        >>> h = enc(x, lengths)   # x : (B, T, 32),  lengths : (B,)
        >>> h.shape
        torch.Size([B, 64])
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

    def forward(self, x: Tensor, lengths: Tensor) -> Tensor:
        """Encode la séquence et retourne le dernier hidden state valide.

        Args:
            x: Séquences paddées de forme ``(B, T, input_size)``.
            lengths: Longueurs réelles de chaque séquence, forme ``(B,)``.
                Doit être un tenseur entier (les valeurs nulles sont clampées à 1).

        Returns:
            ``h_T`` de forme ``(B, hidden_size)`` : dernier hidden state
            valide, extrait depuis ``h_n[-1]`` après packing automatique.
        """
        packed = pack_padded_sequence(
            x,
            lengths.cpu().clamp(min=1),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (h_n, _) = self.lstm(packed)
        # h_n : (num_layers, B, H) — prendre la couche finale
        return h_n[-1]  # (B, H)


class Bottleneck(nn.Module):
    """Goulot d'étranglement linéaire entre l'encodeur et le décodeur.

    Contrairement à un passage direct du hidden state, ce module compresse
    explicitement ``h_T`` vers ``latent_dim`` dimensions avant de le
    re-projeter vers ``hidden_size``. Cette compression force une
    représentation compacte et améliore la capacité de généralisation.

    Architecture :
        ``Linear(hidden_size, latent_dim) → Linear(latent_dim, hidden_size)``
    Pas d'activation entre les deux couches (représentation linéaire du latent).

    Args:
        hidden_size: Dimension de l'état caché (H). Défaut : 64.
        latent_dim:  Dimension de l'espace latent compressé (L). Défaut : 16.

    Example:
        >>> bn = Bottleneck(hidden_size=64, latent_dim=16)
        >>> z  = bn.encode(h)   # (B, 16)  — vecteur latent pour UMAP / SHAP
        >>> h2 = bn(h)          # (B, 64)  — prêt pour le décodeur
    """

    def __init__(self, hidden_size: int = 64, latent_dim: int = 16) -> None:
        super().__init__()
        self.fc_down = nn.Linear(hidden_size, latent_dim)
        self.fc_up   = nn.Linear(latent_dim, hidden_size)
        self.latent_dim  = latent_dim
        self.hidden_size = hidden_size

    def encode(self, h: Tensor) -> Tensor:
        """Projette ``h`` vers l'espace latent compressé (utile pour la viz).

        Args:
            h: Vecteur de forme ``(B, hidden_size)``.

        Returns:
            Tenseur ``(B, latent_dim)``.
        """
        return self.fc_down(h)

    def forward(self, h: Tensor) -> Tensor:
        """Compresse puis re-projette ``h``.

        Args:
            h: Vecteur de forme ``(B, hidden_size)``.

        Returns:
            Vecteur re-projeté de forme ``(B, hidden_size)``.
        """
        return self.fc_up(self.fc_down(h))


class DecoderLSTM(nn.Module):
    """Décodeur LSTM avec reconstruction en ordre inversé.

    Le vecteur latent ``z`` est répété ``seq_len`` fois
    (``unsqueeze(1).repeat(1, seq_len, 1)``) pour former l'entrée du LSTM,
    qui produit ensuite ``x_hat`` en **ordre inversé** de la séquence cible.

    **Ordre inversé (Srivastava et al. 2015)**
    La séquence originale ``[x_1, x_2, …, x_T]`` est reconstruite dans
    l'ordre ``[x_T, x_{T−1}, …, x_1]``. Cette stratégie réduit le chemin
    de gradient moyen entre l'état encodé et les premiers éléments de la
    séquence d'entrée, stabilisant l'entraînement sur de longues séquences.
    ``LSTMAutoencoder.forward`` remet le résultat dans l'ordre original via
    ``x_hat_rev.flip(dims=[1])``.

    Args:
        hidden_size: Dimension de l'état caché LSTM (H). Défaut : 64.
        input_size:  Dimension des features cibles par pas de temps (D).

    Example:
        >>> dec = DecoderLSTM(hidden_size=64, input_size=32)
        >>> x_hat_rev = dec(z, seq_len=10)   # (B, 10, 32) — ordre inversé
        >>> x_hat = x_hat_rev.flip(dims=[1]) # (B, 10, 32) — ordre original
    """

    def __init__(self, hidden_size: int = 64, input_size: int = 32) -> None:
        super().__init__()
        self.lstm   = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.fc_out = nn.Linear(hidden_size, input_size)

    def forward(self, z: Tensor, seq_len: int) -> Tensor:
        """Reconstruit une séquence à partir du vecteur latent.

        Args:
            z:       Vecteur latent re-projeté, forme ``(B, hidden_size)``.
            seq_len: Longueur de la séquence à reconstruire (T).

        Returns:
            ``x_hat_rev`` de forme ``(B, T, input_size)`` en **ordre inversé**.
            Appeler ``.flip(dims=[1])`` pour revenir à l'ordre original.
        """
        # (B, hidden_size) → (B, T, hidden_size) : RepeatVector
        z_rep = z.unsqueeze(1).repeat(1, seq_len, 1)
        out, _ = self.lstm(z_rep)               # (B, T, hidden_size)
        return self.fc_out(out)                  # (B, T, input_size)


# ---------------------------------------------------------------------------
# Modèle principal
# ---------------------------------------------------------------------------


class LSTMAutoencoder(nn.Module):
    """LSTM Encoder-Decoder pour la détection d'anomalies séquentielles.

    Assemble :class:`EncoderLSTM`, :class:`Bottleneck` et :class:`DecoderLSTM`
    en un pipeline complet. Conçu pour le one-class learning : entraîné
    uniquement sur des transactions normales, il obtient une erreur de
    reconstruction élevée sur les fraudes.

    Args:
        input_size:  Dimension des features par pas de temps (D).
        hidden_size: Dimension de l'état caché LSTM (H). Défaut : 64.
        latent_dim:  Dimension de l'espace latent du Bottleneck (L). Défaut : 16.
        num_layers:  Nombre de couches LSTM empilées dans l'encodeur.
        dropout:     Dropout inter-couches encodeur (ignoré si ``num_layers == 1``).

    Example:
        >>> model = LSTMAutoencoder(input_size=32, hidden_size=64, latent_dim=16)
        >>> x_hat = model(x, mask)   # x : (B, T, 32),  mask : (B, T)
        >>> loss  = masked_mse_loss(x, x_hat, mask)
    """

    def __init__(
        self,
        input_size:  int,
        hidden_size: int = 64,
        latent_dim:  int = 16,
        num_layers:  int = 1,
        dropout:     float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder    = EncoderLSTM(input_size, hidden_size, num_layers, dropout)
        self.bottleneck = Bottleneck(hidden_size, latent_dim)
        self.decoder    = DecoderLSTM(hidden_size, input_size)

        # Mémorisés pour la sauvegarde de checkpoint sans YAML
        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.latent_dim  = latent_dim
        self.num_layers  = num_layers

    def encode(self, x: Tensor, mask: Tensor) -> Tensor:
        """Retourne le vecteur latent compressé ``z`` (utile pour UMAP / SHAP).

        Args:
            x:    Séquences paddées ``(B, T, input_size)``.
            mask: Masque binaire ``(B, T)``, 1 = position réelle.

        Returns:
            Tenseur ``(B, latent_dim)``.
        """
        lengths = mask.sum(dim=1).long()
        h_T = self.encoder(x, lengths)
        return self.bottleneck.encode(h_T)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """Encode puis décode la séquence ; retourne la reconstruction dans l'ordre original.

        Internally the decoder produces the sequence in **reversed order**
        (Srivastava et al. 2015) before being flipped back here so that
        ``x_hat[b, t, :]`` is the reconstruction of ``x[b, t, :]``.

        Args:
            x:    Séquences paddées de forme ``(B, T, input_size)``.
            mask: Masque binaire de forme ``(B, T)``; 1 = position réelle,
                0 = padding. Utilisé pour dériver les longueurs réelles.

        Returns:
            ``x_hat`` de forme ``(B, T, input_size)`` dans l'ordre temporel
            original. Les positions de padding ont une valeur calculée mais
            sont ignorées par :func:`masked_mse_loss`.
        """
        lengths = mask.sum(dim=1).long()
        seq_len = x.size(1)

        h_T           = self.encoder(x, lengths)        # (B, H)
        z             = self.bottleneck(h_T)             # (B, H)
        x_hat_rev     = self.decoder(z, seq_len)         # (B, T, D) inversé
        return x_hat_rev.flip(dims=[1])                  # (B, T, D) ordre original

    # ------------------------------------------------------------------
    # Méthodes de score (API compatible avec l'ancien stub)
    # ------------------------------------------------------------------

    def sequence_score(self, x: Tensor, x_hat: Tensor, mask: Tensor) -> Tensor:
        """Score d'anomalie par séquence : MSE moyen sur les positions réelles.

        Args:
            x:    Séquences originales ``(B, T, D)``.
            x_hat: Reconstructions ``(B, T, D)``.
            mask: Masque ``(B, T)``.

        Returns:
            Tenseur ``(B,)`` — score élevé → anomalie probable.
        """
        err  = ((x - x_hat) ** 2).mean(dim=-1)   # (B, T)
        err  = err * mask
        denom = mask.sum(dim=1).clamp(min=1)
        return err.sum(dim=1) / denom             # (B,)

    def timestep_scores(self, x: Tensor, x_hat: Tensor, mask: Tensor) -> Tensor:
        """Score d'anomalie par pas de temps (alias de :func:`per_timestep_error`).

        Args:
            x:    Séquences originales ``(B, T, D)``.
            x_hat: Reconstructions ``(B, T, D)``.
            mask: Masque ``(B, T)``.

        Returns:
            Tenseur ``(B, T)`` — zéro aux positions de padding.
        """
        return per_timestep_error(x, x_hat, mask)


# ---------------------------------------------------------------------------
# Fonctions de perte et de score
# ---------------------------------------------------------------------------


def masked_mse_loss(x: Tensor, x_hat: Tensor, mask: Tensor) -> Tensor:
    """MSE calculée uniquement sur les positions non paddées.

    Formule :

        ``L = Σ_{b,t} mask[b,t] · mean_d((x[b,t,d] − x̂[b,t,d])²)
              ─────────────────────────────────────────────────────
                          Σ_{b,t} mask[b,t]``

    Args:
        x:    Séquences originales de forme ``(B, T, D)``.
        x_hat: Reconstructions de forme ``(B, T, D)``.
        mask: Masque binaire ``(B, T)``; 1 = position réelle, 0 = padding.
            Le masque peut être ``float`` ou ``bool`` — converti en float
            automatiquement.

    Returns:
        Scalaire ``float32`` — loss à minimiser.

    Example:
        >>> loss = masked_mse_loss(x, x_hat, mask)
        >>> loss.backward()
    """
    mask_f  = mask.float()
    sq_err  = ((x - x_hat) ** 2).mean(dim=-1)   # (B, T) — moy. sur features
    masked  = sq_err * mask_f                    # zero-out padding
    n_valid = mask_f.sum().clamp(min=1.0)
    return masked.sum() / n_valid


def per_timestep_error(x: Tensor, x_hat: Tensor, mask: Tensor) -> Tensor:
    """Erreur de reconstruction par pas de temps, utilisée pour localiser l'anomalie.

    Retourne la MSE moyennée sur les features pour chaque position temporelle,
    nulle aux positions de padding. En Phase 03, le pic temporel de cette
    courbe identifie la transaction frauduleuse au sein d'une séquence.

    Args:
        x:    Séquences originales de forme ``(B, T, D)``.
        x_hat: Reconstructions de forme ``(B, T, D)``.
        mask: Masque binaire ``(B, T)``; 1 = position réelle.

    Returns:
        Tenseur ``(B, T)`` de type ``float32``.  Les positions de padding
        valent 0.0 et ne doivent pas être incluses dans des statistiques
        globales sans ré-application du masque.

    Example:
        >>> errs = per_timestep_error(x, x_hat, mask)   # (B, T)
        >>> peak_t = errs.argmax(dim=1)                 # (B,) — position anormale
    """
    sq_err = ((x - x_hat) ** 2).mean(dim=-1)   # (B, T)
    return sq_err * mask.float()               # (B, T) — zéro sur le padding
