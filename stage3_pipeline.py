"""Stage 3: Reproducible Training Pipeline

This stage converts the experimental autoencoder into a reusable ML workflow.

Features:
- Trains autoencoders with multiple latent dimensions
- Saves trained models for inference and reuse
- Stores reconstruction images and latent space visualizations
- Records complete training loss curves
- Supports PCA, t-SNE, and UMAP for latent analysis
- Organizes outputs for Streamlit deployment

Key idea:
Focus on reproducibility, model persistence, and deployment readiness.

Key observations:
- Both models converged smoothly, with loss decreasing every epoch.
- Latent dimension 32 achieved substantially lower reconstruction loss (0.0084) than latent dimension 2 (0.0376).
- Saved models and visualizations eliminate the need for retraining during deployment.

Limitations:
- Fully connected architecture (no convolutional layers)
- Only 10 training epochs
- Evaluated only on the MNIST dataset
- Reconstruction quality measured using MSE only
- Limited latent dimensions evaluated (2 and 32)
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import random

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("⚠ UMAP not installed. Install with: pip install umap-learn")


LATENT_DIMS = [2, 32]
VIS_METHOD = "tsne"     # used for high-dim latent plots (tsne | pca | umap)

EPOCHS = 10
BATCH_SIZE = 64
LR = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


transform = transforms.ToTensor()

train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_data  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=True)


class Autoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim)
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(-1, 784)
        return self.decoder(self.encoder(x))


def train(model, optimizer):
    criterion = nn.MSELoss()
    model.train()

    epoch_losses = []

    for epoch in range(EPOCHS):
        total_loss = 0

        for images, _ in train_loader:
            images = images.to(device)

            output = model(images)
            loss = criterion(output, images.view(-1, 784))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        epoch_losses.append(avg_loss)

        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

    return epoch_losses


def save_reconstructions(model, dim):
    model.eval()

    images, _ = next(iter(test_loader))
    images = images.to(device)

    with torch.no_grad():
        outputs = model(images).view(-1, 28, 28).cpu()
        images = images.view(-1, 28, 28).cpu()

    idx = random.sample(range(len(images)), 8)

    fig, axes = plt.subplots(2, 8, figsize=(12, 3))

    for i, j in enumerate(idx):
        axes[0, i].imshow(images[j], cmap="gray")
        axes[0, i].axis("off")

        axes[1, i].imshow(outputs[j], cmap="gray")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(f"outputs/recon_{dim}.png")
    plt.close()


def get_latents(model):
    model.eval()
    latents, labels = [], []

    with torch.no_grad():
        for images, label in test_loader:
            images = images.to(device)
            z = model.encoder(images.view(-1, 784))

            latents.append(z.cpu())
            labels.append(label)

    return torch.cat(latents).numpy(), torch.cat(labels).numpy()


def reduce_dim(method, data):
    match method:
        case "tsne":
            return TSNE(n_components=2, random_state=42).fit_transform(data)

        case "pca":
            return PCA(n_components=2).fit_transform(data)

        case "umap":
            if not HAS_UMAP:
                raise ImportError("Install umap-learn first")
            return umap.UMAP(n_components=2, random_state=42).fit_transform(data)


def save_latent_plot(model, dim):
    latents, labels = get_latents(model)

    # 2D latent space can be plotted directly — no reduction needed
    if dim == 2:
        reduced = latents
        method_label = "direct"
    else:
        print(f"Running {VIS_METHOD.upper()} on latent dim {dim}...")
        reduced = reduce_dim(VIS_METHOD, latents)
        method_label = VIS_METHOD.upper()

    plt.figure(figsize=(6, 5))
    plt.scatter(reduced[:, 0], reduced[:, 1], c=labels, cmap="tab10", s=1)
    plt.title(f"Latent space — dim {dim} ({method_label})")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(f"outputs/latent_{dim}.png")
    plt.close()

    print(f"Saved outputs/latent_{dim}.png")


loss_history = {}

for dim in LATENT_DIMS:
    print(f"\nTraining latent_dim = {dim}")

    model = Autoencoder(dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    losses = train(model, optimizer)
    loss_history[dim] = losses

    torch.save(model.state_dict(), f"models/autoencoder_{dim}.pt")
    print(f"Saved models/autoencoder_{dim}.pt")

    save_reconstructions(model, dim)
    print(f"Saved outputs/recon_{dim}.png")

    save_latent_plot(model, dim)


plt.figure()

for dim, losses in loss_history.items():
    plt.plot(losses, label=f"dim={dim}")

plt.legend()
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curves")
plt.tight_layout()
plt.savefig("outputs/loss_curve.png")
plt.close()

print("\nAll outputs saved. Ready for Streamlit.")