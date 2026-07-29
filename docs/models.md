# Models

Three anomaly detectors sharing one interface. All are trained on **legitimate transactions only**
and score unseen transactions by how anomalous they appear.

> Several module docstrings reference theory notes under `docs/02_models/` (e.g.
> `01_vae_theory.md`). Those files are not present in the repository; this page consolidates the
> theory those references point at.

## Common interface

`src/models/base.py` defines the hierarchy:

```
AnomalyDetector (ABC)
├── IsolationForestModel          src/models/isolation_forest.py
└── DeepAnomalyDetector (ABC)
    ├── VAE                       src/models/vae.py
    └── LSTMAutoencoder           src/models/lstm_ae.py
```

| Member | Contract |
|---|---|
| `name` | Model identifier |
| `fit(X_train)` | Train on normal data, returns `Self` |
| `score(X)` | Continuous anomaly score — **higher = more anomalous**, always |
| `predict(X, threshold)` | Binary labels derived from `score` (concrete, not overridden) |
| `save(path)` / `load(path)` | Persistence |

`DeepAnomalyDetector` adds `device`, `to(device)` and `n_parameters()`.

The "higher = more anomalous" convention is enforced across all three models even where the
underlying library disagrees — see the Isolation Forest note below. This is what lets
`src/evaluation/` and the dashboard treat the models interchangeably.

---

## Isolation Forest

`src/models/isolation_forest.py` — wraps `sklearn.ensemble.IsolationForest`.

Isolation Forest builds random trees by picking a random feature and a random split point.
Anomalies are isolated in fewer splits than normal points, so the average path length across the
ensemble becomes an anomaly measure (Liu et al. 2012).

### Scoring convention — the important part

scikit-learn exposes two scoring functions whose signs are **inverted** relative to each other and
are easy to confuse:

| sklearn function | Convention |
|---|---|
| `score_samples(X)` | higher = **more normal** (raw, roughly [−1, 0]) |
| `decision_function(X)` | same, offset by `offset_` (> 0 normal, < 0 anomaly) |

The wrapper normalises to the project convention, higher = more anomalous, in [0, 1]:

```
s(x) = clip( (−score_samples(x) − min_train) / (max_train − min_train), 0, 1 )
```

`min_train` and `max_train` are the bounds of `−score_samples` computed **on the training data**
during `fit`. Test samples more anomalous than anything seen in training clip to exactly 1.0.

### Configuration (`configs/iforest.yaml`)

| Key | Value |
|---|---|
| `n_estimators` | 100 |
| `max_samples` | 256 (ψ, per Liu et al. 2012) |
| `contamination` | `auto` |
| `max_features` | 1.0 |
| `random_state` | 42 |

A grid is defined for tuning: `n_estimators` [100, 200, 300], `max_samples` ["auto", 256, 512],
`contamination` [0.001, 0.0017, 0.005].

Artefacts: `checkpoints/iforest/model.joblib`, `scaler.pkl`.

---

## Variational Autoencoder (VAE)

`src/models/vae.py` — the best-performing model in this project.

```
Encoder : input_dim -> h1(64) -> h2(32) -> (fc_mu: 8, fc_logvar: 8)
Decoder : 8 -> h2(32) -> h1(64) -> input_dim      (symmetric)
```

A VAE learns a probabilistic latent representation of normal transactions. Because it is only ever
shown legitimate data, transactions from a different distribution reconstruct poorly, and the
reconstruction error becomes the anomaly score.

### Loss — negative ELBO

`vae_loss()` returns `(total, recon, kl)`:

```
recon = mean_batch( sum_features( (x - x_hat)^2 ) )
kl    = -0.5 * mean_batch( sum_latent( 1 + logvar - mu^2 - exp(logvar) ) )
total = recon + beta * kl
```

Reconstruction is MSE **summed over features** (not divided by D) then averaged over the batch,
consistent with assuming a unit-variance Gaussian decoder. The KL term is the analytic divergence
between `N(mu, sigma^2)` and `N(0, I)` (Kingma & Welling 2013, Appendix B).

`beta = 1.0` gives a standard VAE. `beta > 1` encourages disentanglement (β-VAE, Higgins et al.
2017). Configured at `configs/vae.yaml::model.beta`.

Training uses a **KL warm-up** (`warmup_epochs: 10`): β is annealed from 0, visible in
`checkpoints/vae/history.json` where epoch 0 records `beta: 0.0`. Without warm-up the KL term
dominates early and collapses the latent space.

### Two scoring modes

Selected by `configs/vae.yaml::scoring.method`:

**`reconstruction_error`** — plain MSE between input and reconstruction. Deterministic and fast.

**`reconstruction_probability`** — Monte-Carlo estimate of `−E_q(z|x)[log p(x|z)]` (An & Cho 2015),
over `mc_samples` draws of z through the reparameterisation trick:

```
score(x) = (1/L) * sum_l [ 0.5 * sum_d (x_d - x_hat_d(z_l))^2 ],   z_l ~ N(mu(x), sigma^2(x))
```

Averaging over L draws captures the variance of the posterior `q(z|x)` and discriminates better for
points on the boundary of the normal distribution than a single deterministic pass.

### Configuration (`configs/vae.yaml`)

| Key | Value |
|---|---|
| `latent_dim` | 8 |
| `h1` / `h2` | 64 / 32 |
| `beta` | 1.0 |
| `epochs` | 200 |
| `batch_size` | 256 |
| `learning_rate` | 0.001 |
| `weight_decay` | 1e-5 |
| `warmup_epochs` | 10 |
| `early_stopping_patience` | 15 |
| `grad_clip_norm` | 5.0 |
| `mc_samples` | 10 |
| `threshold_percentile` | 99 |

Artefacts: `checkpoints/vae/model.pth`, `scaler.pkl`, `history.json`.

---

## LSTM-Autoencoder

`src/models/lstm_ae.py` — the only model that sees *sequences* rather than isolated transactions.

```
x (B, T, D)
  -> EncoderLSTM      pack_padded_sequence -> LSTM -> h_T (B, H)
  -> Bottleneck       Linear(H->L) -> Linear(L->H) -> z (B, H)
  -> DecoderLSTM      repeat(T) -> LSTM -> Linear -> flip -> x_hat (B, T, D)
```

B = batch, T = seq_len, D = input_size, H = hidden_size, L = latent_dim.

Two design choices worth noting:

- **Reversed-order reconstruction** (`reverse_output: true`) — the decoder emits the sequence
  backwards, following Srivastava et al. 2015. This shortens the dependency between the encoded
  state and the first reconstructed step, making optimisation easier.
- **Variable-length support** via `pack_padded_sequence` / `pad_packed_sequence`, with
  `masked_mse_loss` so padding never contributes to the loss.

Scoring granularity is configurable: `sequence` (one score per window, via `sequence_score`) or
`timestep` (per-step error, via `timestep_scores` / `per_timestep_error`) for locating *where* in a
sequence the anomaly occurred.

### Configuration (`configs/lstm_ae.yaml`)

| Key | Value |
|---|---|
| `input_size` | 32 |
| `hidden_size` | 64 |
| `latent_dim` | 16 |
| `num_layers` | 1 |
| `dropout` | 0.0 |
| `reverse_output` | true |
| `sequence.strategy` | `sliding_window` (or `per_user`) |
| `sequence.length` | 10 |
| `sequence.stride` | 1 |
| `epochs` | 300 |
| `batch_size` | 128 |
| `early_stopping_patience` | 20 |

Sequences are built by `src/data/sequence_builder.py`. Two checkpoint generations are committed:
`checkpoints/lstm_ae/` and `checkpoints/lstm_ae_v2/`.

Evaluated on **PaySim** rather than Kaggle CCF, because the Kaggle features are PCA-anonymised and
carry no usable per-user temporal structure.

---

## Comparison

| | Isolation Forest | VAE | LSTM-AE |
|---|---|---|---|
| Framework | scikit-learn | PyTorch | PyTorch |
| Input | tabular row | tabular row | sequence (B, T, D) |
| Score | normalised isolation depth | reconstruction error / MC probability | masked reconstruction error |
| Training cost | seconds, CPU | minutes, GPU helpful | longest |
| Dataset | Kaggle CCF | Kaggle CCF | PaySim |
| AUC-PR | 0.0497 | **0.1139** | 0.0527 |
| Recall | 0.2692 | **0.4423** | 0.2065 |

Full results and how to read them: [evaluation.md](evaluation.md).

## References

- Liu, Ting & Zhou (2012) — *Isolation-Based Anomaly Detection*
- Kingma & Welling (2013) — *Auto-Encoding Variational Bayes*
- An & Cho (2015) — *Variational Autoencoder based Anomaly Detection using Reconstruction Probability*
- Srivastava, Mansimov & Salakhutdinov (2015) — *Unsupervised Learning of Video Representations using LSTMs*
- Higgins et al. (2017) — *β-VAE*
