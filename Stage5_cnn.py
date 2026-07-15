"""
Stage 5: Convolutional Autoencoder (CNN)

This stage replaces the fully connected autoencoder with a convolutional architecture
to better preserve spatial information in image data.

Features:
- Convolutional encoder and decoder architecture
- Trains CNN autoencoders with multiple latent dimensions
- Saves pretrained models, reconstructions, latent visualizations, and loss curves
- Supports PCA, t-SNE, and UMAP for latent space analysis
- Includes Mac MPS compatibility for stable GPU training

Key idea:
Leverage convolutional layers to learn richer spatial features and improve image
reconstruction compared to the baseline MLP autoencoder.

Key observations:
- CNN latent dim 32 achieved the lowest reconstruction loss (0.0053).
- CNN models produced sharper, more detailed reconstructions than the MLP baseline.
- Higher latent dimensions retained more image information and improved reconstruction quality.

Limitations:
- Trained only on the MNIST dataset
- Only two latent dimensions (2 and 32) evaluated
- Reconstruction quality measured using MSE only
- Single training run (no repeated experiments)
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import random


try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

LATENT_DIMS = [2, 32]
VIS_METHOD = "tsne"

EPOCHS = 10
BATCH_SIZE = 64
LR = 1e-3

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

os.makedirs("models_cnn", exist_ok=True)
os.makedirs("outputs_cnn", exist_ok=True)


transform = transforms.ToTensor()

train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_data  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

# ⚠ FIX: num_workers=0 for Mac stability
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader  = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


class CNNAutoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.encoder_fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )

        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64 * 7 * 7),
            nn.ReLU()
        )

        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 2, stride=2),
            nn.Sigmoid()
        )

    def encoder(self, x):
        x = self.encoder_conv(x)
        x = x.view(x.size(0), -1)
        return self.encoder_fc(x)

    def decoder(self, z):
        x = self.decoder_fc(z)
        x = x.view(x.size(0), 64, 7, 7)
        return self.decoder_conv(x)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train(model, optimizer):
    criterion = nn.MSELoss()
    model.train()

    losses = []

    for epoch in range(EPOCHS):
        total_loss = 0

        for images, _ in train_loader:
            images = images.to(device)

            output = model(images)
            loss = criterion(output, images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg = total_loss / len(train_loader)
        losses.append(avg)

        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg:.4f}")

    return losses


def save_reconstructions(model, dim):
    model.eval()

    images, _ = next(iter(test_loader))
    images = images.to(device)

    with torch.no_grad():
        outputs = model(images).cpu()
        images = images.cpu()

    idx = random.sample(range(len(images)), 8)

    fig, axes = plt.subplots(2, 8, figsize=(12, 3))

    for i, j in enumerate(idx):
        axes[0, i].imshow(images[j].squeeze(), cmap="gray")
        axes[0, i].axis("off")

        axes[1, i].imshow(outputs[j].squeeze(), cmap="gray")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(f"outputs_cnn/recon_{dim}.png")
    plt.close()


def get_latents(model):
    model.eval()
    latents, labels = [], []

    with torch.no_grad():
        for images, label in test_loader:
            images = images.to(device)
            z = model.encoder(images)

            latents.append(z.cpu())
            labels.append(label)

    return torch.cat(latents).numpy(), torch.cat(labels).numpy()

def reduce_dim(method, data):
    if method == "tsne":
        return TSNE(n_components=2, random_state=42).fit_transform(data)
    elif method == "pca":
        return PCA(n_components=2).fit_transform(data)
    elif method == "umap" and HAS_UMAP:
        return umap.UMAP(n_components=2).fit_transform(data)
    else:
        raise ValueError("Invalid method")

def save_latent_plot(model, dim):
    latents, labels = get_latents(model)

    if dim == 2:
        reduced = latents
    else:
        reduced = reduce_dim(VIS_METHOD, latents)

    plt.figure(figsize=(6, 5))
    plt.scatter(reduced[:, 0], reduced[:, 1], c=labels, cmap="tab10", s=1)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(f"outputs_cnn/latent_{dim}.png")
    plt.close()


def main():
    loss_history = {}

    for dim in LATENT_DIMS:
        print(f"\nTraining CNN — latent_dim = {dim}")

        model = CNNAutoencoder(dim).to(device)
        optimizer = optim.Adam(model.parameters(), lr=LR)

        losses = train(model, optimizer)
        loss_history[dim] = losses

        torch.save(model.state_dict(), f"models_cnn/cnn_autoencoder_{dim}.pt")

        save_reconstructions(model, dim)
        save_latent_plot(model, dim)

    plt.figure()
    for dim, losses in loss_history.items():
        plt.plot(losses, label=f"dim={dim}")

    plt.legend()
    plt.savefig("outputs_cnn/loss_curve.png")
    plt.close()

    print("\nAll outputs saved.")

if __name__ == "__main__":
    main()