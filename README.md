# VAE Anomaly Detection on MNIST 🔍

A complete implementation of **Variational Autoencoder (VAE)** for anomaly detection on the MNIST dataset using PyTorch. The model is trained exclusively on digit "0" and demonstrates its inability to reconstruct unseen digits (1-9), effectively detecting them as anomalies.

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

---

## 🗂️ Project Structure

```
VAE/
├── vae_anomaly_detection.py    # Main VAE implementation script (500+ lines with detailed comments)
├── prepare_mnist_data.py        # Helper script to download and prepare MNIST dataset
├── requirements.txt             # Python dependencies
├── data/                        # MNIST dataset (created after running prepare script)
│   └── mnist_dataset.csv
├── output/                      # Generated visualizations and model checkpoints
│   ├── vae_model.pth
│   ├── reconstruction_error_histogram.png
│   ├── reconstruction_digit_0.png
│   └── reconstruction_digit_7.png
└── README.md                    # This file
```

---

## 🚀 Quick Start

### Prerequisites

✅ **CUDA-compatible GPU** (Required - script enforces CUDA)  
✅ **Python 3.8+**  
✅ **Virtual environment activated** (you mentioned you already have this)

### Step 1: Prepare the Dataset

Your current `mnist_dataset.csv` doesn't include labels. Run this helper script to download the complete MNIST dataset with labels:

```powershell
python prepare_mnist_data.py
```

This will:
- Download MNIST from torchvision (train + test = 70,000 images)
- Convert to CSV format: `label, pixel0, pixel1, ..., pixel783`
- Save to `data/mnist_dataset.csv`

### Step 2: Run the VAE Training & Anomaly Detection

```powershell
python vae_anomaly_detection.py
```

The script will automatically:
1. ✅ Check for CUDA availability (throws error if not available)
2. 📊 Load data (train on digit 0, test on all digits)
3. 🧠 Create Conv VAE model with architecture details
4. 🏋️ Train for 20 epochs on digit 0 only
5. 💾 Save model to `output/vae_model.pth`
6. 📈 Compute reconstruction errors for all test samples
7. 🎨 Generate visualizations:
   - Histogram comparing normal vs anomaly reconstruction errors
   - Original vs Reconstructed grid for digit 0 (should be good)
   - Original vs Reconstructed grid for digit 7 (should be poor)

---

## 📊 Expected Results

### Reconstruction Error Distribution

| Class | Mean Error | Interpretation |
|-------|-----------|----------------|
| Digit 0 (Normal) | ~0.001 - 0.003 | ✅ Low error - well reconstructed |
| Digits 1-9 (Anomaly) | ~0.01 - 0.05 | ❌ High error - poorly reconstructed |

**Anomaly Detection Rule:** Images with reconstruction error > threshold are flagged as anomalies.

### Visualizations

1. **`reconstruction_error_histogram.png`**  
   Shows clear separation between normal (blue) and anomaly (red) distributions.

2. **`reconstruction_digit_0.png`**  
   Top row: Original digit 0 images  
   Bottom row: Reconstructed images (should look nearly identical)

3. **`reconstruction_digit_7.png`**  
   Top row: Original digit 7 images  
   Bottom row: Reconstructed images (should look blurry/distorted - model fails!)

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

The `vae_anomaly_detection.py` script contains **500+ lines** with detailed comments explaining:

- **Lines 1-40:** Imports and CUDA enforcement
- **Lines 41-58:** Hyperparameters configuration
- **Lines 60-150:** Custom dataset class for MNIST CSV
- **Lines 152-350:** ConvVAE model architecture
  - `encode()`: Image → latent parameters (mu, logvar)
  - `reparameterize()`: Sampling with reparameterization trick
  - `decode()`: Latent vector → reconstructed image
- **Lines 352-410:** ELBO loss function (BCE + KLD)
- **Lines 412-450:** Reconstruction error computation
- **Lines 452-520:** Training loop
- **Lines 522-620:** Visualization functions
- **Lines 622-730:** Main execution pipeline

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

### Error: "CSV file does not contain labels"

**Solution:** Run `python prepare_mnist_data.py` to download the dataset with proper labels.

### Low GPU Memory

**Solution:** Reduce `BATCH_SIZE` in the script (e.g., from 128 to 64 or 32).

---

## 📚 Dependencies

See [requirements.txt](requirements.txt) for complete list. Key dependencies:

- `torch==2.6.0+cu124` (PyTorch with CUDA 12.4)
- `torchvision==0.21.0+cu124` (For MNIST download)
- `matplotlib==3.10.8` (Visualizations)
- `pandas==2.x` (CSV handling)
- `numpy==2.4.2` (Numerical operations)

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

## 👨‍💻 Author

Created as a demonstration of VAE-based anomaly detection with comprehensive code documentation.

**Key Features:**
- ✅ Enforced CUDA requirement
- ✅ Train only on digit 0
- ✅ Conv2D VAE architecture
- ✅ Reparameterization trick
- ✅ ELBO loss (BCE + KLD)
- ✅ MSE-based anomaly detection
- ✅ Comprehensive visualizations
- ✅ 500+ lines with detailed comments

---

**Happy Anomaly Detecting! 🎉**
