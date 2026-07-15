# Autoencoder Latent Space Explorer

### Exploring Representation Learning through Autoencoders, CNNs, and Interactive Visualization

An end to end deep learning project exploring how autoencoders learn compact latent representations of handwritten digits from the MNIST dataset. The project progresses through five stages from a baseline implementation to an interactive Streamlit application covering experimentation, visualization, reproducible pipelines, and deployment.

---

## Project Overview

An **autoencoder** is an unsupervised neural network that learns to compress input data into a lower dimensional **latent space**, then reconstruct the original input from that compressed representation.

This project investigates:

- How much can an image be compressed before reconstruction quality deteriorates?
- How does latent dimensionality affect learned representations?
- How do MLP and CNN autoencoders compare?
- What do latent spaces actually look like?
- How can trained models be deployed as an interactive application?

---

# Project Structure

```text
Autoencoder-Latent-Space-Explorer/
│
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── stage1_baseline.py
├── stage2_exploration.py
├── stage3_pipeline.py
├── stage4_streamlit.py
├── stage5_cnn.py
│
├── models/
├── models_cnn/
├── outputs/
├── outputs_cnn/
└── data/
```

---

# Project Progression

## Stage 1 — Baseline Autoencoder

Implemented a simple fully connected autoencoder to understand how neural networks compress and reconstruct handwritten digits.

**Focus**

- Baseline MLP autoencoder
- Latent dimensions: 2 and 32
- Initial reconstruction analysis

---

## Stage 2 — Experimental Analysis

Expanded the baseline into a structured experimental pipeline.

**Features**

- Compared latent dimensions: **2, 8, 16, 32**
- Reconstruction quality comparison
- PCA
- t-SNE
- UMAP
- Loss vs latent dimension analysis

**Key Finding**

Increasing latent dimensionality substantially improved reconstruction quality, while improvements diminished beyond approximately 16 latent dimensions.

---

## Stage 3 — Reproducible Training Pipeline

Converted the experimental code into a reusable machine learning pipeline.

**Features**

- Saved trained models
- Saved reconstruction images
- Saved latent space visualizations
- Training loss history
- Structured output folders
- Streamlit-ready assets

---

## Stage 4 — Interactive Streamlit Application

Built an interactive application for exploring trained models without retraining.

**Features**

- Draw your own digit
- Real-time reconstruction
- MLP vs CNN comparison
- Latent vector visualization
- Latent space explorer
- Training loss comparison
- Interactive explanation of the encoding and decoding process

---

## Stage 5 — CNN Autoencoder

Replaced the fully connected architecture with convolutional layers to preserve spatial information.

**Features**

- Convolutional encoder and decoder
- Apple Silicon (MPS) support
- Saved CNN models
- CNN latent space visualization
- CNN reconstruction comparison

**Key Finding**

The CNN autoencoder achieved significantly lower reconstruction loss and produced noticeably sharper reconstructions than the MLP model.

---


## Results : Switch them for my own results

| Model | Latent Dim | Reconstruction Loss |
|-------|----------- |---------------------|
| MLP   | 2          | 0.0376              |
| MLP   | 32         | 0.0084              |
| CNN   | 2          | 0.0384              |
| CNN   | 32         | 0.0053              |

CNN with 32-dimensional latent space achieves ~4× lower loss than the equivalent MLP.

---
### Observations

- Increasing latent dimensionality consistently improved reconstruction quality.
- The CNN autoencoder outperformed the MLP when sufficient latent capacity was available.
- The CNN with a 32-dimensional latent space achieved the lowest reconstruction loss (**0.0053**).

---

# Example Outputs

### Reconstruction Comparison

Original MNIST digits vs reconstructed outputs for different latent dimensions.

### Latent Space Visualization

2D latent representations generated using PCA, t-SNE, and UMAP.

### Training Loss Curves

Comparison of convergence across latent dimensions and architectures.

### Interactive Streamlit Interface

- Draw a digit
- View reconstruction
- Compare MLP and CNN models
- Explore latent representations

---

# Getting Started

## Install Dependencies

```bash
pip install -r requirements.txt
```

or

```bash
pip install torch torchvision streamlit matplotlib numpy scikit-learn umap-learn pillow streamlit-drawable-canvas
```

---

## Train the Models

### MLP Autoencoder

```bash
python stage3_pipeline.py
```

### CNN Autoencoder

```bash
python stage5_cnn.py
```

---

## Launch the Streamlit App

```bash
streamlit run stage4_streamlit.py
```

MNIST will automatically download on first run.

---

# Technologies Used

- PyTorch
- Streamlit
- NumPy
- Matplotlib
- scikit-learn
- UMAP
- Pillow
- MNIST Dataset

---

# What I Learned

Through this project I gained practical experience with:

- Autoencoders and unsupervised representation learning
- Latent space analysis
- Dimensionality reduction using PCA, t-SNE, and UMAP
- CNN architectures for image reconstruction
- Building reproducible machine learning pipelines
- Saving and loading trained PyTorch models
- Deploying ML models using Streamlit
- Comparing neural network architectures through experimentation

---

# Future Improvements

- Variational Autoencoders (VAE)
- Denoising Autoencoders
- Fashion-MNIST and CIFAR-10 experiments
- Latent space interpolation
- Image generation from sampled latent vectors
- Hyperparameter optimization
- Additional quantitative evaluation metrics (SSIM, PSNR)

---

# Author

**Rakshita Singh**

Software Engineering student interested in Machine Learning, AI, and Software Development.

---

## License

This project is licensed under the MIT License.