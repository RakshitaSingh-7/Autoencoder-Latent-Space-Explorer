"""
Stage 2: This stage expands the initial autoencoder into a structured experimental pipeline.

- Trains multiple autoencoders with different latent dimensions [2, 8, 16, 32]
- Compares reconstruction quality across compression levels
- Extracts and visualizes latent spaces
- Applies PCA, t-SNE, and UMAP for dimensionality reduction comparison
- Evaluates how latent size impacts information retention

Key idea:
This stage focuses on understanding the tradeoff between compression (low latent dim)
and reconstruction quality (high latent dim).

Key observations:
Larger latent dimensions reduce reconstruction loss.
- Reconstruction improvements diminish as latent size increases.
- Higher dimensional latent spaces produce better separated embeddings.

Limitations:
-Fully connected architecture so no convolutional layers
- Only 10 training epochs
- Evaluated only on the MNIST dataset
- Reconstruction quality measured using MSE only
- Single training run (no repeated experiments)

"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
import numpy as np

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap

LATENT_DIMS = [2, 8, 16, 32]   # different compression levels to compare
VIS_METHOD = "umap"            
EPOCHS = 10
BATCH_SIZE = 64
LR = 1e-3

# Use GPU if available for faster training
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data():
    transform = transforms.ToTensor()

    #handwritten digits 0 to 9
    train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_data  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    # Batch + shuffle training data for better optimization
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)

    # Test data is not shuffled for consistent evaluation
    test_loader  = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, test_loader


train_loader, test_loader = load_data()

#Autoencoder
class Autoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        # Encoder: compress 784-dimensional input into latent space
        self.encoder = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim)
        )

        # Decoder: reconstruct image from latent representation
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid()  # output normalized to [0,1]
        )

    def forward(self, x):
        x = x.view(-1, 784)

        # Encode → latent representation → decode reconstruction
        z = self.encoder(x)
        out = self.decoder(z)
        return out

#Training
def train(model, optimizer):
    criterion = nn.MSELoss()  # pixel-level reconstruction loss
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0

        for images, _ in train_loader:
            images = images.to(device)

            # Forward pass: reconstruct images
            output = model(images)

            # Compare reconstruction vs original
            loss = criterion(output, images.view(-1, 784))

            # Backpropagation step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f}")

    return total_loss / len(train_loader)

# LATENT SPACE EXTRACTION
def get_latents(model):
    model.eval()
    latents, labels = [], []

    with torch.no_grad():
        for images, label in test_loader:
            images = images.to(device)

            # Extract only encoder output (latent representation)
            z = model.encoder(images.view(-1, 784))

            latents.append(z.cpu())
            labels.append(label)

    return torch.cat(latents).numpy(), torch.cat(labels).numpy()

# DIMENSION REDUCTION 
def reduce_dim(method, data):
    match method:
        case "tsne":
            print("Running t-SNE...")
            return TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(data)

        case "pca":
            print("Running PCA...")
            return PCA(n_components=2).fit_transform(data)

        case "umap":
            print("Running UMAP...")
            reducer = umap.UMAP(n_components=2, random_state=42)
            return reducer.fit_transform(data)

        case _:
            raise ValueError("Method must be 'tsne', 'pca', or 'umap'")



def plot_latent(z, labels, title):
    plt.figure(figsize=(6, 5))
    plt.scatter(z[:, 0], z[:, 1], c=labels, cmap="tab10", s=1)
    plt.title(title)
    plt.colorbar()
    plt.show()


def show_reconstructions(model, title, n=8):
    model.eval()

    with torch.no_grad():
        images, _ = next(iter(test_loader))
        images = images.to(device)

        outputs = model(images).view(-1, 28, 28).cpu()
        images = images.view(-1, 28, 28).cpu()

    fig, axes = plt.subplots(2, n, figsize=(12, 3))

    for i in range(n):
        # Original images (top row)
        axes[0, i].imshow(images[i], cmap="gray")
        axes[0, i].axis("off")

        # Reconstructed images (bottom row)
        axes[1, i].imshow(outputs[i], cmap="gray")
        axes[1, i].axis("off")

    axes[0, 0].set_title(f"{title} - Original")
    axes[1, 0].set_title(f"{title} - Reconstructed")

    plt.tight_layout()
    plt.show()


# EXPERIMENT RUN (TRAINING MULTIPLE MODELS)
models = {}
losses = {}

for dim in LATENT_DIMS:
    print(f"\nTraining latent dim = {dim}")

    model = Autoencoder(dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    loss = train(model, optimizer)

    models[dim] = model
    losses[dim] = loss

    # Show reconstruction quality for each latent size
    show_reconstructions(model, f"Latent Dim = {dim}")


# LATENT SPACE VISUALIZATION
# 2D latent model (direct representation)
latents_2d, labels = get_latents(models[2])

# Highest dimensional model for comparison
latents_high, _ = get_latents(models[max(LATENT_DIMS)])

# Reduce high-dim latent space to 2D for visualization
latents_reduced = reduce_dim(VIS_METHOD, latents_high)

# Compare low vs high latent representations
plot_latent(latents_2d, labels, "Latent Space (2D Autoencoder)")
plot_latent(latents_reduced, labels, f"Latent Space ({VIS_METHOD.upper()} on high-dim)")


# LOSS VS LATENT DIMENSION
plt.figure()

plt.plot(list(losses.keys()), list(losses.values()), marker="o")
plt.xlabel("Latent Dimension")
plt.ylabel("Reconstruction Loss")
plt.title("Loss vs Latent Dimension")

plt.show()