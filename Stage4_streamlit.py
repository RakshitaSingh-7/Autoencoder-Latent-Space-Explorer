"""
Stage 4: Interactive Streamlit Application

This stage deploys the trained autoencoders as an interactive web application.

Features:
- Loads pretrained MLP and CNN autoencoders (no retraining required)
- Compare MLP and CNN architectures
- Interactive digit drawing and reconstruction
- Visualize latent representations
- Display reconstruction examples and training loss curves
- Explain the encoding and decoding process in real time

Key idea:
Transform the trained models into an interactive tool for exploring latent space learning,
reconstruction quality, and the impact of architecture and latent dimension.

Key observations:
- CNN autoencoders preserve spatial information and produce sharper reconstructions.
- Higher latent dimensions retain more information and improve reconstruction quality.
- Model persistence enables fast inference without retraining.

Limitations:
- Supports only pretrained models and predefined latent dimensions
- Trained solely on the MNIST dataset
- Limited to autoencoder inference (no online training)
- Evaluation based primarily on reconstruction quality
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import random
import os


class Autoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 64),  nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 256),        nn.ReLU(),
            nn.Linear(256, 784),       nn.Sigmoid()
        )
    def forward(self, x):
        x = x.view(-1, 784)
        return self.decoder(self.encoder(x))


class CNNAutoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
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
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=2, stride=2),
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


@st.cache_resource
def load_model(dim, model_type):
    if model_type == "CNN":
        model = CNNAutoencoder(dim)
        path = f"models_cnn/cnn_autoencoder_{dim}.pt"
    else:
        model = Autoencoder(dim)
        path = f"models/autoencoder_{dim}.pt"

    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

@st.cache_resource
def load_test_data():
    transform = transforms.ToTensor()
    test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    return DataLoader(test_data, batch_size=64, shuffle=True)


st.set_page_config(page_title="Autoencoder Explorer", layout="wide")
st.title("Autoencoder Latent Space Explorer")
st.caption("How does latent dimension and architecture affect reconstruction quality?")


with st.sidebar:
    st.header("Controls")

    model_type = st.radio("Model architecture", ["MLP", "CNN"])
    dim = st.selectbox("Latent dimension", [2, 32])
    tab = st.radio("View", ["Draw & Reconstruct", "Reconstructions", "Latent space", "Loss curve"])

    st.divider()
    st.caption(f"Architecture: {model_type}")
    st.caption(f"Latent dim: {dim}")
    st.caption("Dataset: MNIST")

    if model_type == "CNN":
        st.info("CNN preserves spatial structure — better reconstructions especially on complex digits.")
    else:
        st.info("MLP treats pixels independently — faster but loses spatial relationships.")

model = load_model(dim, model_type)
test_loader = load_test_data()

# output folder depends on model type
out_folder = "outputs_cnn" if model_type == "CNN" else "outputs"


if tab == "Draw & Reconstruct":
    st.subheader("Draw a digit — watch the autoencoder reconstruct it")

    col1, col2, col3 = st.columns([2, 1, 2])

    with col1:
        st.markdown("**Draw here**")
        canvas = st_canvas(
            fill_color="black",
            stroke_width=18,
            stroke_color="white",
            background_color="black",
            height=200,
            width=200,
            drawing_mode="freedraw",
            key="canvas"
        )

    with col2:
        st.markdown(" ")
        st.markdown(" ")
        st.markdown(" ")
        st.markdown("### What's happening?")
        st.markdown(f"""
**Step 1 — Preprocess**
Your drawing is resized to 28×28 pixels to match MNIST format.

---

**Step 2 — Encode**
{"784 pixels → passed through convolutional filters that detect edges and shapes → compressed to" if model_type == "CNN" else "784 pixel values → compressed to"} **{dim} numbers**.
This is the latent vector.

---

**Step 3 — Decode**
Those **{dim} numbers** are expanded back to 784 pixels.
The model reconstructs what it thinks your digit looks like.

---

**Why {model_type}?**
{"CNN understands spatial structure — it looks at neighbourhoods of pixels, not just individual values. This is why it handles complex digit shapes better." if model_type == "CNN" else "MLP treats every pixel independently — no awareness of which pixels are neighbours. Works but loses spatial context."}
        """)

    with col3:
        st.markdown("**Reconstructed**")

        if canvas.image_data is not None:
            # Preprocess to MNIST format
            img = Image.fromarray(canvas.image_data.astype("uint8"))
            img = img.convert("L")
            img = img.resize((28, 28))
            img_array = np.array(img) / 255.0

            if model_type == "CNN":
                # CNN expects (batch, channel, height, width)
                tensor = torch.tensor(img_array, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                with torch.no_grad():
                    output = model(tensor).squeeze().numpy()
                with torch.no_grad():
                    z = model.encoder(tensor).squeeze().numpy()
            else:
                # MLP expects flat vector
                tensor = torch.tensor(img_array, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    output = model(tensor).view(28, 28).numpy()
                with torch.no_grad():
                    z = model.encoder(tensor.view(1, -1)).squeeze().numpy()

            fig, axes = plt.subplots(1, 2, figsize=(4, 2))
            axes[0].imshow(img_array, cmap="gray")
            axes[0].set_title("Input", fontsize=9)
            axes[0].axis("off")

            axes[1].imshow(output, cmap="gray")
            axes[1].set_title("Reconstructed", fontsize=9)
            axes[1].axis("off")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Show latent vector
            st.markdown("**Latent vector**")
            if dim == 2:
                st.markdown(f"`z = [{z[0]:.3f}, {z[1]:.3f}]`")
                st.caption("Just 2 numbers represent your entire drawing.")
            else:
                st.markdown(f"`z = [{', '.join(f'{v:.2f}' for v in z[:8])} ...]`")
                st.caption(f"Showing first 8 of {dim} values.")
        else:
            st.info("Draw a digit on the left to see the reconstruction.")


elif tab == "Reconstructions":
    st.subheader(f"{model_type} reconstructions — latent dim {dim}")

    path = f"{out_folder}/recon_{dim}.png"
    if os.path.exists(path):
        st.image(path)
        st.caption("Top row: original MNIST digits. Bottom row: autoencoder reconstructions.")
    else:
        st.info(f"Run {'stage5_cnn.py' if model_type == 'CNN' else 'stage3_pipeline.py'} first.")


elif tab == "Latent space":
    st.subheader(f"{model_type} latent space — dim {dim}")

    path = f"{out_folder}/latent_{dim}.png"
    if os.path.exists(path):
        st.image(path)
        st.caption(
            "Each point is a test image projected into 2D. "
            "Colours represent digit classes (0–9). "
            "Tighter clusters = better learned representations."
        )
    else:
        st.info(f"Run {'stage5_cnn.py' if model_type == 'CNN' else 'stage3_pipeline.py'} first.")


elif tab == "Loss curve":
    st.subheader(f"{model_type} training loss curves")

    path = f"{out_folder}/loss_curve.png"
    if os.path.exists(path):
        st.image(path)
        st.caption(
            "Lower loss = better reconstruction. "
            "CNN dim 32 achieves significantly lower loss than the MLP equivalent."
        )
    else:
        st.info(f"Run {'stage5_cnn.py' if model_type == 'CNN' else 'stage3_pipeline.py'} first.")