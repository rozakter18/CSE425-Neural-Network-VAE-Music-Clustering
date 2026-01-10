"""
Generic training loop shared by all VAE variants. One function, one config
dict per run — avoids the original report's problem of hyperparameters
drifting across sections.
"""
import random
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from .vae import vae_loss

try:
    import torch_directml
    HAS_DIRECTML = True
except ImportError:
    HAS_DIRECTML = False


def set_seed(seed: int = 42):
    """Seeds Python's random, numpy, and torch (CPU + CUDA if present) so
    VAE weight initialization, DataLoader shuffling, and reparameterization
    noise are all reproducible run-to-run. Call this ONCE at the very
    start of each run script's main(), before any model is constructed.

    Note: DirectML (Intel/AMD GPU backend) does not currently expose its
    own seedable RNG the way CUDA does, so runs on DirectML may still
    show small numerical differences between runs even with this set —
    worth noting honestly in your report rather than promising perfect
    bit-for-bit reproducibility on that backend specifically.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_best_device():
    """Pick the best available device.
    NVIDIA -> CUDA. Intel/AMD on Windows -> DirectML. Apple Silicon -> MPS.
    Falls back to CPU otherwise."""
    if torch.cuda.is_available():
        return "cuda"
    if HAS_DIRECTML:
        return torch_directml.device()
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_vae(
    model,
    X: np.ndarray,
    C: np.ndarray = None,          # one-hot condition matrix, only for CVAE
    sample_weights: np.ndarray = None,  # inverse-frequency weights, see src/balancing.py
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    beta: float = 1.0,
    kl_anneal: bool = False,        # ramp beta from 0 -> target over training (helps CVAE avoid posterior collapse)
    patience: int = 5,
    device: str = None,
    verbose: bool = True,
):
    device = device or get_best_device()
    print(f"  using device: {device}")
    model = model.to(device)

    X_t = torch.tensor(X, dtype=torch.float32)
    if C is not None:
        C_t = torch.tensor(C, dtype=torch.float32)
        dataset = TensorDataset(X_t, C_t)
    else:
        dataset = TensorDataset(X_t)

    if sample_weights is not None:
        from torch.utils.data import WeightedRandomSampler
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=False)
        if verbose:
            print("  using weighted sampling (class imbalance correction)")
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    history = []

    for epoch in range(epochs):
        model.train()
        anneal_window = max(1, epochs // 4)
        still_annealing = kl_anneal and (epoch + 1) < anneal_window
        current_beta = beta * min(1.0, (epoch + 1) / anneal_window) if kl_anneal else beta

        epoch_loss, epoch_recon, epoch_kl, n_batches = 0.0, 0.0, 0.0, 0
        for batch in loader:
            if C is not None:
                xb, cb = batch
                xb, cb = xb.to(device), cb.to(device)
                recon, mu, logvar = model(xb, cb)
            else:
                (xb,) = batch
                xb = xb.to(device)
                recon, mu, logvar = model(xb)

            loss, recon_l, kl_l = vae_loss(recon, xb, mu, logvar, beta=current_beta)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_recon += recon_l
            epoch_kl += kl_l
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / n_batches
        history.append({"epoch": epoch, "loss": avg_loss,
                         "recon": epoch_recon / n_batches, "kl": epoch_kl / n_batches,
                         "beta": current_beta})

        if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch:3d}  loss={avg_loss:.4f}  recon={epoch_recon/n_batches:.4f}  "
                  f"kl={epoch_kl/n_batches:.4f}  beta={current_beta:.2f}")

        if still_annealing:
            # Beta is still increasing, so avg_loss isn't comparable
            # epoch-to-epoch (the formula itself is shifting). Don't let
            # this window count toward "no improvement" — that previously
            # caused early stopping to trigger mid-anneal (e.g. at epoch
            # 10 of a 25-epoch ramp), undertraining the model before beta
            # ever reached its target value.
            if avg_loss < best_loss - 1e-4:
                best_loss = avg_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            continue

        if avg_loss < best_loss - 1e-4:
            best_loss = avg_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                if verbose:
                    print(f"  early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def get_latents(model, X: np.ndarray, C: np.ndarray = None, device: str = None) -> np.ndarray:
    """Encode X to latent means (mu) — the standard representation used
    for downstream clustering."""
    device = device or get_best_device()
    model = model.to(device).eval()
    X_t = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        if C is not None:
            C_t = torch.tensor(C, dtype=torch.float32).to(device)
            mu, _ = model.encode(X_t, C_t)
        else:
            mu, _ = model.encode(X_t)
    return mu.cpu().numpy()
