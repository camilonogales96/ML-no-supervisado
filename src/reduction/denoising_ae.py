"""
FASE 5D · Contraste Profundo: Autoencoder Denoising (MLP desde cero en PyTorch)
Reemplaza RNN/LSTM/GRU por capas densas con corrupción gaussiana + dropout
para evaluar si un espacio latente no lineal mejora la calidad de los clústeres GMM.
"""

from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import normalize


class DenoisingAutoencoder(nn.Module):
    """Autoencoder Denoising simétrico con activaciones GELU y LayerNorm."""

    def __init__(self, input_dim: int, latent_dim: int = 12, dropout: float = 0.2):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, 64),
            nn.GELU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor, noise_std: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training and noise_std > 0:
            corrupted = self.dropout(x + torch.randn_like(x) * noise_std)
        else:
            corrupted = x
        z = self.encoder(corrupted)
        x_hat = self.decoder(z)
        return z, x_hat


def train_denoising_autoencoder(
    X: np.ndarray,
    latent_dim: int = 12,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 0.002,
    noise_std: float = 0.08,
    seed: int = 42,
    save_path: Optional[str] = None,
) -> Tuple[np.ndarray, float]:
    """Entrena el Autoencoder Denoising y devuelve el espacio latente L2-normalizado."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    tensor_x = torch.from_numpy(X.astype(np.float32))
    loader = DataLoader(TensorDataset(tensor_x), batch_size=batch_size, shuffle=True)

    model = DenoisingAutoencoder(input_dim=X.shape[1], latent_dim=latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.MSELoss()

    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        for (bx,) in loader:
            optimizer.zero_grad()
            _, x_hat = model(bx, noise_std=noise_std)
            loss = criterion(x_hat, bx)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(bx)
        final_loss = epoch_loss / len(X)

    model.eval()
    with torch.no_grad():
        z_all, _ = model(tensor_x, noise_std=0.0)
        Z = normalize(z_all.numpy(), norm="l2").astype(np.float32)

    if save_path:
        torch.save({"state_dict": model.state_dict(), "input_dim": X.shape[1], "latent_dim": latent_dim}, save_path)

    return Z, round(float(final_loss), 6)
