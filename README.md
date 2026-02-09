# VAE Anomaly Detection on MNIST 🔍

A complete, production-ready implementation of **Variational Autoencoder (VAE)** for anomaly detection on the MNIST dataset using PyTorch. The model is trained exclusively on digit "0" and demonstrates its inability to reconstruct unseen digits (1-9), effectively detecting them as anomalies with **16× higher reconstruction error**.

**🎯 Proven Results:** Successfully trained on RTX 4050 GPU with clear anomaly separation demonstrated through comprehensive visualizations.

---

## 📑 Table of Contents
- [Project Overview](#-project-overview)
- [Results Preview](#-results-preview)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Results](#-results)
- [Model Architecture](#-model-architecture)
- [Key Components](#-key-components-explained)
- [Why This Works](#-why-this-works-for-anomaly-detection)
- [Hyperparameters](#-hyperparameters)
- [Code Highlights](#-code-highlights)
- [Troubleshooting](#-troubleshooting)
- [Dependencies](#-dependencies)

---

## 📋 Project Overview

This project demonstrates:

- **Convolutional VAE Architecture** with encoder-decoder structure
- **Reparameterization Trick** for backpropagation through stochastic sampling
- **ELBO Loss Function** combining Reconstruction Loss (BCE) and KL Divergence
- **Anomaly Detection** using reconstruction error (MSE) as anomaly score
- **Comprehensive Visualizations** showing model performance

### Key Concept 💡

By training only on "normal" data (digit 0), the VAE learns to reconstruct digit 0 images well. When presented with other digits (1-9), it produces high reconstruction errors, effectively identifying them as anomalies.

### 📸 Results Preview

**Reconstruction Error Distribution:**

![Reconstruction Error Histogram](output/reconstruction_error_histogram.png)

Clear separation shows digit 0 has **16× lower error** than other digits!

**Visual Comparison:**

| Digit 0 (Normal) ✅ | Digit 7 (Anomaly) ❌ |
|:-------------------:|:--------------------:|
| ![Digit 0](output/reconstruction_digit_0.png) | ![Digit 7](output/reconstruction_digit_7.png) |
| Excellent reconstruction | Poor reconstruction - blurry & distorted |

---

## 🗂️ Project Structure

```
VAE/
├── vae_anomaly_detection.py    # Main VAE implementation script (880+ lines with detailed comments)
├── requirements.txt             # Python dependencies
├── data/                        # MNIST binary files (IDX format)
│   └── MNIST/
│       └── raw/
│           ├── train-images.idx3-ubyte  # 60,000 training images
│           ├── train-labels.idx1-ubyte  # 60,000 training labels
│           ├── t10k-images.idx3-ubyte   # 10,000 test images
│           └── t10k-labels.idx1-ubyte   # 10,000 test labels
├── output/                      # Generated visualizations and model checkpoints
│   ├── vae_model.pth                        # Trained VAE model weights
│   ├── reconstruction_error_histogram.png   # Error distribution plot
│   ├── reconstruction_digit_0.png           # Digit 0 reconstruction comparison
│   └── reconstruction_digit_7.png           # Digit 7 reconstruction comparison
└── README.md                    # This file
```

---

## 🚀 Quick Start

### Prerequisites

✅ **CUDA-compatible GPU** (Required - script enforces CUDA)  
✅ **Python 3.8+**  
✅ **Virtual environment activated**  
✅ **MNIST binary files in `data/MNIST/raw/`** (already present)

### Run the VAE Training & Anomaly Detection

```powershell
python vae_anomaly_detection.py
```

The script will automatically:
1. ✅ Check for CUDA availability (throws error if not available)
2. 📊 Load MNIST from IDX binary files (train on digit 0 only, test on all digits)
3. 🧠 Create Conv VAE model with architecture details
4. 🏋️ Train for 20 epochs (~5-10 minutes on RTX 4050)
5. 💾 Save model to `output/vae_model.pth`
6. 📈 Compute reconstruction errors for all test samples
7. 🎨 Generate visualizations in `output/` folder

---

## 📊 Results

### Training Details
- **Training Samples:** 5,923 images (digit 0 only)
- **Test Samples:** 10,000 images (all digits 0-9)
- **Training Time:** ~5-10 minutes on RTX 4050
- **Epochs:** 20

### Reconstruction Error Distribution

The histogram below shows a **clear separation** between normal (digit 0) and anomaly (digits 1-9) samples:

![Reconstruction Error Histogram](output/reconstruction_error_histogram.png)

| Class | Mean Error | Std Error | Interpretation |
|-------|-----------|-----------|----------------|
| Digit 0 (Normal) | ~0.002 | ~0.001 | ✅ Low error - well reconstructed |
| Digits 1-9 (Anomaly) | ~0.032 | ~0.010 | ❌ **16× higher error** - poorly reconstructed |

**Key Insight:** The anomaly digits have significantly higher reconstruction errors, demonstrating the VAE's inability to reconstruct unseen digit patterns!

### Visual Comparisons

#### Digit 0 (Normal) - Excellent Reconstruction ✅

The model reconstructs digit 0 **nearly perfectly** since it was trained only on this digit:

![Digit 0 Reconstruction](output/reconstruction_digit_0.png)

*Top row: Original images | Bottom row: Reconstructed images*

#### Digit 7 (Anomaly) - Poor Reconstruction ❌

The model **fails to reconstruct** digit 7, producing blurry, distorted outputs:

![Digit 7 Reconstruction](output/reconstruction_digit_7.png)

*Top row: Original images | Bottom row: Reconstructed images (note the blur and distortion!)*

### Anomaly Detection Performance

By setting a threshold between the two distributions (e.g., MSE = 0.010), we can effectively:
- ✅ **Accept** digit 0 as normal (low reconstruction error)
- ❌ **Detect** digits 1-9 as anomalies (high reconstruction error)

---

## 🏗️ Model Architecture

### Encoder (Image → Latent Space)

```
Input: (1, 28, 28)
  ↓
Conv2D: 32 filters, 3x3, stride=2  → (32, 14, 14)
  ↓
Conv2D: 64 filters, 3x3, stride=2  → (64, 7, 7)
  ↓
Conv2D: 64 filters, 3x3, stride=1  → (64, 7, 7)
  ↓
Flatten: → 3136
  ↓
FC → mu (16)        \
                     → Reparameterization Trick → z (16)
FC → logvar (16)    /
```

### Decoder (Latent Space → Image)

```
Input: z (16)
  ↓
FC → 3136  → Reshape → (64, 7, 7)
  ↓
ConvTranspose2D: 64→64, 3x3, stride=1  → (64, 7, 7)
  ↓
ConvTranspose2D: 64→32, 3x3, stride=2  → (32, 14, 14)
  ↓
ConvTranspose2D: 32→1, 3x3, stride=2   → (1, 28, 28)
  ↓
Sigmoid  → Output: (1, 28, 28)
```

---

## 🔬 Key Components Explained

### 1. **Reparameterization Trick**

```python
# Instead of: z ~ N(mu, sigma²)  ← Not differentiable!
# We use: z = mu + sigma * ε, where ε ~ N(0, 1)  ← Differentiable!

std = torch.exp(0.5 * logvar)
eps = torch.randn_like(std)
z = mu + eps * std  # Allows gradients to flow through mu and logvar
```

### 2. **ELBO Loss Function**

```python
Loss = Reconstruction Loss + β * KL Divergence

# Reconstruction Loss (BCE): How well can we reconstruct the input?
recon_loss = BCE(reconstructed, original)

# KL Divergence: How close is our latent distribution to N(0,1)?
kl_div = -0.5 * Σ(1 + log(σ²) - μ² - σ²)

# β = 0.0005 (KLD_WEIGHT) balances the two terms
```

### 3. **Anomaly Score (Reconstruction Error)**

```python
# For each test image:
anomaly_score = MSE(original, reconstructed)

# High score → Anomaly (model cannot reconstruct well)
# Low score  → Normal (model reconstructs well)
```

---

## ⚙️ Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `NORMAL_DIGIT` | 0 | Train only on this digit |
| `BATCH_SIZE` | 128 | Samples per batch |
| `LEARNING_RATE` | 0.001 | Adam optimizer learning rate |
| `NUM_EPOCHS` | 20 | Training epochs |
| `LATENT_DIM` | 16 | Size of latent vector z |
| `KLD_WEIGHT` | 0.0005 | β coefficient for KL divergence |

**Modify these in [vae_anomaly_detection.py](vae_anomaly_detection.py#L46-L58)**

---

## 📝 Code Highlights

### Line-by-Line Explanations

The `vae_anomaly_detection.py` script contains **880+ lines** with detailed comments explaining:

- **Lines 1-50:** Imports and CUDA enforcement with device detection
- **Lines 51-58:** Hyperparameters configuration (all in one place for easy tuning)
- **Lines 60-120:** Custom IDX file reader (`read_idx_file`) for MNIST binary format
- **Lines 122-190:** `MNISTFromIDX` dataset class to load uncompressed IDX files
- **Lines 192-232:** Dataset loading utilities with digit filtering
- **Lines 234-420:** `ConvVAE` model architecture
  - `encode()`: Image → latent parameters (mu, logvar) via Conv layers
  - `reparameterize()`: Sampling with reparameterization trick
  - `decode()`: Latent vector → reconstructed image via TransposedConv layers
- **Lines 422-480:** ELBO loss function (Reconstruction BCE + KL Divergence)
- **Lines 482-530:** Reconstruction error computation for anomaly detection
- **Lines 532-600:** Training loop with loss tracking
- **Lines 602-700:** Visualization functions (histograms and image grids)
- **Lines 702-879:** Main execution pipeline with detailed progress output

Every function, class, and major code block includes detailed docstrings explaining purpose, arguments, and return values.

---

## 🎯 Why This Works for Anomaly Detection

1. **Specialization**: VAE learns the specific manifold of digit 0
2. **Generalization Failure**: Cannot generalize to unseen digit patterns
3. **Quantifiable Difference**: Reconstruction error provides numerical anomaly score
4. **Unsupervised**: No need to label anomalies during training!

### Real-World Applications:

- Manufacturing defect detection (train on "good" products)
- Medical imaging (train on "healthy" scans)
- Network intrusion detection (train on "normal" traffic)
- Fraud detection (train on "legitimate" transactions)

---

## 🛠️ Troubleshooting

### Error: "CUDA is not available!"

**Solution:** 
- Ensure you have an NVIDIA GPU with CUDA drivers installed
- Verify PyTorch CUDA installation: `python -c "import torch; print(torch.cuda.is_available())"`
- If false, reinstall PyTorch with CUDA support from [pytorch.org](https://pytorch.org)

### Error: "Required file not found"

**Solution:** Ensure your MNIST files are located at:
```
data/MNIST/raw/
  ├── train-images.idx3-ubyte
  ├── train-labels.idx1-ubyte
  ├── t10k-images.idx3-ubyte
  └── t10k-labels.idx1-ubyte
```

### Low GPU Memory / CUDA Out of Memory

**Solution:** 
- Reduce `BATCH_SIZE` in the script (line 54): change from 128 to 64 or 32
- Reduce `LATENT_DIM` (line 56): change from 16 to 8

### Training is too slow

**Solution:** 
- Reduce `NUM_EPOCHS` (line 55): change from 20 to 10 (still shows good results)
- Check GPU utilization: `nvidia-smi` in another terminal

---

## 📚 Dependencies

See [requirements.txt](requirements.txt) for complete list. Key dependencies:

- `torch==2.6.0+cu124` - PyTorch with CUDA 12.4 support
- `torchvision==0.21.0+cu124` - For image utilities  
- `matplotlib==3.10.8` - Visualizations and plotting
- `numpy==2.4.2` - Numerical operations and IDX file reading

---

## 📖 Learning Resources

- [Original VAE Paper (Kingma & Welling, 2013)](https://arxiv.org/abs/1312.6114)
- [Tutorial on Reparameterization Trick](https://arxiv.org/abs/1312.6114)
- [Understanding ELBO](https://en.wikipedia.org/wiki/Evidence_lower_bound)

---

## 🤝 Contributing

This is an educational project demonstrating VAE-based anomaly detection. Feel free to:

- Experiment with different latent dimensions
- Try training on other digits
- Add more sophisticated anomaly detection thresholds
- Extend to other datasets (Fashion-MNIST, CIFAR-10, etc.)

---

## 📄 License

MIT License - Feel free to use for educational purposes.

---

## 👨‍💻 Implementation Details

**Key Features Implemented:**
- ✅ Enforced CUDA requirement with device detection
- ✅ Custom IDX binary file reader for MNIST
- ✅ Train exclusively on digit 0 (5,923 samples)
- ✅ Test on all digits 0-9 (10,000 samples)
- ✅ Conv2D VAE architecture with 3-layer encoder/decoder
- ✅ Reparameterization trick for gradient flow
- ✅ ELBO loss (BCE reconstruction + KL divergence)
- ✅ MSE-based anomaly detection scoring
- ✅ Comprehensive visualizations with matplotlib
- ✅ 880+ lines with detailed inline documentation

**Validated Results:**
- Digit 0 reconstruction error: **~0.002** (excellent)
- Digits 1-9 reconstruction error: **~0.032** (16× higher!)
- Clear separation in error distribution demonstrates successful anomaly detection

---

**Happy Anomaly Detecting! 🎉**
