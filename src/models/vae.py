"""Variational Autoencoder (VAE) pour la détection d'anomalies.

Implémente l'encodeur (mu, logvar), le reparametrization trick, le décodeur,
et le calcul de l'ELBO (reconstruction MSE + KL divergence).
Référence théorique : docs/02_models/01_vae_theory.md.

Architecture
------------
Encoder : input_dim → h1 → h2 → (fc_mu: latent_dim, fc_logvar: latent_dim)
Decoder : latent_dim → h2 → h1 → input_dim  (symétrique)

Dimensions par défaut (configurables via ``configs/vae.yaml``) :
    h1=64, h2=32, latent_dim=8.

Scores d'anomalie disponibles (Phase 03)
-----------------------------------------
* **MSE** : ``(x - x̂)²`` — déterministe, rapide.
* **Probabilité de reconstruction MC** (An & Cho 2015) :
  :func:`reconstruction_probability` — estime ``-E_q[log p(x|z)]``
  par Monte-Carlo sur ``n_samples`` tirages, valeur élevée = plus anormal.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


# ---------------------------------------------------------------------------
# Sous-réseaux
# ---------------------------------------------------------------------------


class Encoder(nn.Module):
    """Encodeur du VAE : projette x vers les paramètres de q(z|x).

    Architecture :
        ``Linear(input_dim, h1) → ReLU → Linear(h1, h2) → ReLU``
    puis deux têtes indépendantes :
        ``fc_mu : Linear(h2, latent_dim)``
        ``fc_logvar : Linear(h2, latent_dim)``

    Args:
        input_dim: Dimension du vecteur de features d'entrée.
        latent_dim: Dimension de l'espace latent z.
            Lit ``configs/vae.yaml::model.latent_dim``.
        h1: Taille de la première couche cachée.
            Lit ``configs/vae.yaml::model.h1``.
        h2: Taille de la deuxième couche cachée.
            Lit ``configs/vae.yaml::model.h2``.

    Example:
        >>> enc = Encoder(input_dim=32, latent_dim=8)
        >>> mu, logvar = enc(x)   # x : (B, 32)
        >>> mu.shape, logvar.shape
        (torch.Size([B, 8]), torch.Size([B, 8]))
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 8,
        h1: int = 64,
        h2: int = 32,
    ) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(h2, latent_dim)
        self.fc_logvar = nn.Linear(h2, latent_dim)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Encode x en paramètres de la distribution variationnelle q(z|x).

        Args:
            x: Batch de features de forme ``(batch, input_dim)``.

        Returns:
            Tuple ``(mu, logvar)``, chaque tenseur de forme
            ``(batch, latent_dim)`` :

            - ``mu``     : moyenne de q(z|x).
            - ``logvar`` : log-variance (log σ²) de q(z|x).
        """
        h = self.shared(x)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    """Décodeur du VAE : reconstruit x̂ depuis le vecteur latent z.

    Architecture symétrique de l'Encoder :
        ``Linear(latent_dim, h2) → ReLU → Linear(h2, h1) → ReLU → Linear(h1, input_dim)``

    Pas d'activation finale : les features normalisées (StandardScaler) ne
    sont pas bornées dans [0, 1], donc la sortie reste linéaire.

    Args:
        latent_dim: Dimension de l'espace latent z.
            Lit ``configs/vae.yaml::model.latent_dim``.
        input_dim: Dimension de la reconstruction (= ``input_dim`` de
            l'Encoder). Lit ``configs/vae.yaml::model.input_dim``.
        h1: Taille de la première couche cachée de l'Encoder, inversé ici.
            Lit ``configs/vae.yaml::model.h1``.
        h2: Taille de la deuxième couche cachée.
            Lit ``configs/vae.yaml::model.h2``.

    Example:
        >>> dec = Decoder(latent_dim=8, input_dim=32)
        >>> x_hat = dec(z)   # z : (B, 8)
        >>> x_hat.shape
        torch.Size([B, 32])
    """

    def __init__(
        self,
        latent_dim: int = 8,
        input_dim: int = 30,
        h1: int = 64,
        h2: int = 32,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.ReLU(),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, input_dim),
        )

    def forward(self, z: Tensor) -> Tensor:
        """Reconstruit x̂ depuis le vecteur latent z.

        Args:
            z: Vecteur latent de forme ``(batch, latent_dim)``.

        Returns:
            Reconstruction x̂ de forme ``(batch, input_dim)``.
        """
        return self.net(z)


# ---------------------------------------------------------------------------
# Modèle principal
# ---------------------------------------------------------------------------


class VAE(nn.Module):
    """Variational Autoencoder pour la détection d'anomalies tabulaires.

    Combine :class:`Encoder` et :class:`Decoder` avec le reparametrization
    trick (Kingma & Welling 2013) pour permettre la backpropagation à travers
    l'échantillonnage stochastique de z.

    L'entraînement minimise l'ELBO négatif :

        ``L(x) = E_q[log p(x|z)] − β · KL(q(z|x) ‖ p(z))``

    via :func:`vae_loss`.  Pour la détection d'anomalies, on exploite ensuite
    le score MSE ou :func:`reconstruction_probability` (An & Cho 2015).

    Args:
        input_dim: Dimension des features d'entrée (ex. 32 pour CCF).
            Configuré via ``configs/vae.yaml::model.input_dim``.
        latent_dim: Dimension de l'espace latent z.
            Configuré via ``configs/vae.yaml::model.latent_dim``.
        h1: Taille de la première couche cachée encodeur/décodeur.
            Configuré via ``configs/vae.yaml::model.h1``.
        h2: Taille de la deuxième couche cachée.
            Configuré via ``configs/vae.yaml::model.h2``.

    Attributes:
        input_dim: Dimension d'entrée mémorisée pour la sauvegarde.
        latent_dim: Dimension de l'espace latent.
        encoder: Réseau :class:`Encoder`.
        decoder: Réseau :class:`Decoder`.

    Example:
        >>> model = VAE(input_dim=32, latent_dim=8)
        >>> x_hat, mu, logvar = model(x_batch)          # x_batch : (B, 32)
        >>> loss, recon, kl = vae_loss(x_batch, x_hat, mu, logvar, beta=1.0)
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 8,
        h1: int = 64,
        h2: int = 32,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder = Encoder(input_dim, latent_dim, h1, h2)
        self.decoder = Decoder(latent_dim, input_dim, h1, h2)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """Tire z depuis q(z|x) via le reparametrization trick.

        Formule : ``z = mu + exp(0.5 · logvar) · ε``,  ε ~ N(0, I)

        L'aléatoire est déplacé vers ε (sans gradient), ce qui permet de
        backpropager à travers z jusqu'aux paramètres de l'encodeur.

        Args:
            mu: Moyenne de q(z|x), forme ``(batch, latent_dim)``.
            logvar: Log-variance de q(z|x), forme ``(batch, latent_dim)``.

        Returns:
            Vecteur latent z de forme ``(batch, latent_dim)``.

        Note:
            Utilise ``exp(0.5 * logvar)`` plutôt que ``sqrt(exp(logvar))``
            pour la stabilité numérique.  Actif même en mode ``eval`` —
            nécessaire pour :func:`reconstruction_probability` (MC sampling).
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Passe avant complète : encode → reparamétrize → décode.

        Args:
            x: Batch de features de forme ``(batch, input_dim)``.

        Returns:
            Tuple ``(x_hat, mu, logvar)`` :

            - ``x_hat``  : reconstruction, forme ``(batch, input_dim)``.
            - ``mu``     : moyenne latente, forme ``(batch, latent_dim)``.
            - ``logvar`` : log-variance latente, forme ``(batch, latent_dim)``.

        Example:
            >>> x_hat, mu, logvar = model(x_batch)
            >>> loss, recon, kl = vae_loss(x_batch, x_hat, mu, logvar)
        """
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decoder(z)
        return x_hat, mu, logvar


# ---------------------------------------------------------------------------
# Fonction de perte
# ---------------------------------------------------------------------------


def vae_loss(
    x: Tensor,
    x_hat: Tensor,
    mu: Tensor,
    logvar: Tensor,
    beta: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Calcule l'ELBO négatif : reconstruction MSE + β × KL divergence.

    Formules :

        ``recon = mean_batch( sum_features( (x − x̂)² ) )``

        ``kl    = −0.5 · mean_batch( sum_latent( 1 + logvar − μ² − exp(logvar) ) )``

        ``total = recon + β · kl``

    La reconstruction est une MSE sommée sur les features (pas de division par
    ``D``) puis moyennée sur le batch, cohérent avec l'hypothèse d'un décodeur
    gaussien à variance unitaire.

    Le terme KL est la divergence analytique entre N(μ, σ²) et N(0, I)
    (Kingma & Welling 2013, Annexe B).

    β=1 donne un VAE standard (ELBO) ; β>1 favorise le disentanglement
    (Higgins et al. 2017, β-VAE). Configuré via
    ``configs/vae.yaml::model.beta``.

    Args:
        x: Entrée originale, forme ``(batch, input_dim)``.
        x_hat: Reconstruction du décodeur, forme ``(batch, input_dim)``.
        mu: Moyenne latente de l'encodeur, forme ``(batch, latent_dim)``.
        logvar: Log-variance latente, forme ``(batch, latent_dim)``.
        beta: Facteur de pondération de la KL (défaut 1.0).

    Returns:
        Tuple de trois scalaires ``(total_loss, recon_loss, kl_loss)``.

        - ``total_loss`` : loss d'entraînement à minimiser.
        - ``recon_loss`` : terme de reconstruction (MSE).
        - ``kl_loss``    : terme de régularisation KL ≥ 0.

    Example:
        >>> x_hat, mu, logvar = model(x_batch)
        >>> loss, recon, kl = vae_loss(x_batch, x_hat, mu, logvar, beta=1.0)
        >>> loss.backward()
    """
    # MSE sommée sur les features, moyennée sur le batch
    recon_loss: Tensor = ((x - x_hat) ** 2).sum(dim=1).mean()

    # KL analytique : -0.5 * Σ(1 + logvar - mu² - exp(logvar))
    kl_loss: Tensor = (
        -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
    )

    total_loss: Tensor = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss


# ---------------------------------------------------------------------------
# Score d'anomalie probabiliste (An & Cho 2015)
# ---------------------------------------------------------------------------


@torch.no_grad()
def reconstruction_probability(
    model: VAE,
    x: Tensor,
    n_samples: int = 10,
) -> Tensor:
    """Score d'anomalie par probabilité de reconstruction Monte-Carlo.

    Estime ``−E_{q(z|x)}[log p(x|z)]`` par ``n_samples`` tirages de z via le
    reparametrization trick (An & Cho 2015).  Convention : **valeur élevée =
    plus anormal**, cohérent avec l'erreur de reconstruction MSE.

    Formule :

        ``score(x) = (1/L) · Σ_l [ 0.5 · Σ_d (x_d − x̂_d(z^l))² ]``

        ``z^l ~ q(z|x) = N(μ(x), σ²(x))``

    avec ``log p(x|z) ≈ −0.5 · Σ_d(x_d − x̂_d)²`` (décodeur gaussien unitaire,
    terme constant ignoré).

    Avantage vs MSE simple : la moyenne sur L tirages capture la variance de
    la distribution postérieure q(z|x) et discrimine mieux les anomalies en
    bordure de la distribution des normaux.

    Args:
        model: VAE entraîné (instance de :class:`VAE`).
        x: Batch de features de forme ``(batch, input_dim)``.
        n_samples: Nombre de tirages Monte-Carlo de z.
            Configuré via ``configs/vae.yaml::scoring.mc_samples``.

    Returns:
        Tenseur 1-D ``float32`` de forme ``(batch,)`` avec des valeurs
        positives.  Score élevé → fort score d'anomalie.

    Note:
        Le modèle est temporairement mis en mode ``eval`` pendant l'appel et
        restauré à son état initial ensuite.  La fonction n'accumule pas de
        gradient (décorée ``@torch.no_grad()``).

    References:
        An, J., & Cho, S. (2015). Variational autoencoder based anomaly
        detection using reconstruction probability. ICDM Workshop on
        Deep Learning, 3(1).

    Example:
        >>> model.eval()
        >>> scores = reconstruction_probability(model, x_test, n_samples=10)
        >>> assert scores.shape == (len(x_test),)
    """
    was_training = model.training
    model.eval()
    try:
        mu, logvar = model.encoder(x)          # (batch, latent_dim)
        neg_log_probs: list[Tensor] = []
        for _ in range(n_samples):
            z = model.reparameterize(mu, logvar)
            x_hat = model.decoder(z)
            # -log p(x|z) ≈ 0.5 * Σ_d (x_d - x̂_d)²   [Gaussien unitaire]
            neg_log_p = 0.5 * ((x - x_hat) ** 2).sum(dim=1)   # (batch,)
            neg_log_probs.append(neg_log_p)
        # Moyenne sur L tirages → (batch,)
        score: Tensor = torch.stack(neg_log_probs, dim=0).mean(dim=0)
    finally:
        model.train(was_training)
    return score
