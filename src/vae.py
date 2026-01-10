"""
PyTorch VAE architectures for the three project phases.

  BasicVAE    - Easy task: simple feed-forward encoder/decoder
  EnhancedVAE - Medium task: deeper, BatchNorm + residual connections
  BetaVAE     - Hard task: EnhancedVAE architecture + beta-weighted KL term
  CVAE        - Hard task: EnhancedVAE architecture conditioned on a
                one-hot label (e.g. genre) concatenated at encoder input
                and decoder input

All four share the same forward-pass contract:
    recon, mu, logvar = model(x [, c])
so a single train_vae() loop in train.py can drive any of them.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )

    def forward(self, x):
        return F.relu(x + self.net(x))


class BasicVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x, c=None):
        # c is accepted (and ignored) purely so BasicVAE shares the same
        # encode(x, c=None) interface as EnhancedVAE/BetaVAE/CVAE — lets
        # get_latents() in train.py call any model uniformly without
        # needing to special-case BasicVAE.
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, c=None):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


class EnhancedVAE(nn.Module):
    """Deeper architecture with residual + BatchNorm blocks, used as the
    base for the Medium task and as the backbone for BetaVAE/CVAE."""

    def __init__(self, input_dim, latent_dim=64, hidden_dim=256,
                 n_blocks=2, condition_dim=0):
        super().__init__()
        self.condition_dim = condition_dim
        enc_in = input_dim + condition_dim

        self.input_proj = nn.Sequential(
            nn.Linear(enc_in, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU()
        )
        self.enc_blocks = nn.ModuleList([_ResidualBlock(hidden_dim) for _ in range(n_blocks)])
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        dec_in = latent_dim + condition_dim
        self.dec_proj = nn.Sequential(
            nn.Linear(dec_in, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU()
        )
        self.dec_blocks = nn.ModuleList([_ResidualBlock(hidden_dim) for _ in range(n_blocks)])
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def encode(self, x, c=None):
        h = torch.cat([x, c], dim=1) if c is not None else x
        h = self.input_proj(h)
        for block in self.enc_blocks:
            h = block(h)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, c=None):
        h = torch.cat([z, c], dim=1) if c is not None else z
        h = self.dec_proj(h)
        for block in self.dec_blocks:
            h = block(h)
        return self.output_proj(h)

    def forward(self, x, c=None):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, c)
        return recon, mu, logvar


class BetaVAE(EnhancedVAE):
    """Same architecture as EnhancedVAE; beta is applied in the loss
    function (see train.py), not the architecture itself."""
    pass


class CVAE(EnhancedVAE):
    """Conditional VAE: requires condition_dim > 0 and a one-hot condition
    tensor `c` passed to forward()."""

    def __init__(self, input_dim, condition_dim, latent_dim=64, hidden_dim=256, n_blocks=2):
        assert condition_dim > 0, "CVAE requires condition_dim > 0 (e.g. one-hot genre)"
        super().__init__(input_dim, latent_dim, hidden_dim, n_blocks, condition_dim)


def vae_loss(recon, x, mu, logvar, beta: float = 1.0):
    """Reconstruction (MSE) + beta-weighted KL divergence.
    beta=1.0 recovers the standard VAE ELBO."""
    recon_loss = F.mse_loss(recon, x, reduction="mean")
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl_loss, recon_loss.item(), kl_loss.item()
