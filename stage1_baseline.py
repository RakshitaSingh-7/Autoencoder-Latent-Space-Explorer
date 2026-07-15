"""
Stage 1: 
- Training two autoencoders: latent dim 2 and 32
- Visualising latent space using PCA and t-SNE
- Compares reconstruction quality between both models

Key observations:
- PCA struggles to clearly separate digit classes since its not linearly separable
- t-SNE produces clearer clustering due to nonlinear structure

Limitations identified:
- Hardcoded to only 2 latent dimensions
- No config section
- No model saving or output exports
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
 
# MNIST images are converted into tensors and loaded into training and testing sets
transform = transforms.ToTensor()

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_data  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

#DataLoader batches data for efficient training and shuffling
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=64, shuffle=False) #isn't shuffled

#AUTOENCODER 
#Encoder compresses 28x28(784)-> latent_dim(2 or 32)
#Decoder reconstructs latent_dim-> 784
class Autoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        # Encoder: compress input into lower dimensional latent space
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
            nn.Sigmoid()
        )

    def forward(self, x):
        # Flatten 28x28 image into 784 vector
        x = x.view(-1, 784)
        # Encode → latent representation → decode
        z = self.encoder(x)
        out = self.decoder(z)
        return out


# Select GPU (faster training) if available otherwise use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# MSE loss used for pixel level reconstruction error
criterion = nn.MSELoss()

# Two separate models to compare latent space sizes
model_2d = Autoencoder(2).to(device)
model_32d = Autoencoder(32).to(device)

# Adam optimizer for both models (why adam?)
optimizer_2d = optim.Adam(model_2d.parameters(), lr=1e-3)
optimizer_32d = optim.Adam(model_32d.parameters(), lr=1e-3)

#TRAINING

def train(model, optimizer, epochs=10):
    model.train()
    # Track training loss per epoch
    for epoch in range(epochs):
        total_loss = 0

        for images, _ in train_loader:
            images = images.to(device)

            # Forward pass: reconstruct images
            output = model(images)
            # Compare reconstructed vs original image
            loss = criterion(output, images.view(-1, 784))

            # Backpropagation step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f}")

print("Training 2D latent model...")
train(model_2d, optimizer_2d)

print("\nTraining 32D latent model...")
train(model_32d, optimizer_32d)


# Extract latent representations from encoder for visualization
def get_latents(model):
    model.eval()
    latents, labels = [], []

    with torch.no_grad():
        for images, label in test_loader:
            images = images.to(device)
            # Pass through encoder only (not decoder)
            z = model.encoder(images.view(-1, 784))

            latents.append(z.cpu())
            labels.append(label)

    latents = torch.cat(latents).numpy()
    labels = torch.cat(labels).numpy()
    return latents, labels

latents_2d, labels = get_latents(model_2d)
latents_32d, _ = get_latents(model_32d)

# DIMENSION REDUCTION 
# PCA - linear projection of latent space
print("Running PCA...")
pca = PCA(n_components=2)
latents_32d_pca = pca.fit_transform(latents_32d)

# t-SNE - nonlinear projection preserving local structure
print("Running t-SNE...")
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
latents_32d_tsne = tsne.fit_transform(latents_32d)

#LATENT SPACE VISUALISATION 
# Comparing the 2D model vs PCA vs t-SNE projections
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Direct 2D latent space (forced compression)
axes[0].scatter(latents_2d[:, 0], latents_2d[:, 1],
                c=labels, cmap='tab10', s=1)
axes[0].set_title("Latent Space (2D Autoencoder)")

# PCA
axes[1].scatter(latents_32d_pca[:, 0], latents_32d_pca[:, 1],
                c=labels, cmap='tab10', s=1)
axes[1].set_title("32D → PCA")

# t-SNE
scatter = axes[2].scatter(latents_32d_tsne[:, 0], latents_32d_tsne[:, 1],
                          c=labels, cmap='tab10', s=1)
axes[2].set_title("32D → t-SNE")

cbar = fig.colorbar(scatter, ax=axes[2], fraction=0.046, pad=0.08)
cbar.set_label("Digit")
fig.suptitle("Latent Space Comparison: Direct vs PCA vs t-SNE", fontsize=14)


plt.tight_layout()
#plt.subplots_adjust(right=0.85)
plt.show()

#RECONSTRUCTION VISUALISATION 
# Comparing original vs reconstructed images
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
        axes[0, i].imshow(images[i], cmap='gray')
        axes[0, i].axis('off')
        # Reconstructed images (bottom row)
        axes[1, i].imshow(outputs[i], cmap='gray')
        axes[1, i].axis('off')

    axes[0, 0].set_title(f"{title} - Original")
    axes[1, 0].set_title(f"{title} - Reconstructed")

    plt.tight_layout()
    plt.show()


show_reconstructions(model_2d, "Latent Dim = 2")
show_reconstructions(model_32d, "Latent Dim = 32")