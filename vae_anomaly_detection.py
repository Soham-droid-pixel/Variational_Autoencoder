"""
VAE Anomaly Detection on MNIST Dataset
=======================================
This script implements a Convolutional Variational Autoencoder (VAE) to detect anomalies
by training only on digit '0' and testing on all digits (0-9).
The model will reconstruct normal data well but fail on unseen digits.
"""

# ============================================================================
# IMPORTS
# ============================================================================

import torch  # PyTorch core library for tensor operations and neural networks
import torch.nn as nn  # Neural network modules (layers, loss functions)
import torch.nn.functional as F  # Functional interface for activations and operations
from torch.utils.data import Dataset, DataLoader  # Data loading utilities
import numpy as np  # For numerical operations on arrays
import matplotlib.pyplot as plt  # For creating plots and visualizations
from torchvision.utils import make_grid  # For creating image grids
import os  # For file path operations
from typing import Tuple  # For type hints

# ============================================================================
# CUDA DEVICE CHECK (ENFORCED)
# ============================================================================

# Check if CUDA is available; if not, raise an error as per requirements
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available! This script requires a CUDA-enabled GPU. "
        "Please ensure you have:\n"
        "1. A CUDA-compatible NVIDIA GPU\n"
        "2. Proper CUDA drivers installed\n"
        "3. PyTorch with CUDA support installed"
    )

# Set device to CUDA
device = torch.device("cuda")
print(f"✓ CUDA is available! Using device: {torch.cuda.get_device_name(0)}")
print(f"  Device index: {device}")
print(f"  CUDA version: {torch.version.cuda}\n")


# ============================================================================
# HYPERPARAMETERS
# ============================================================================

# Dataset parameters
DATA_PATH = "data"  # Path to MNIST data folder
NORMAL_DIGIT = 0  # Train only on this digit (normal class)
ANOMALY_DIGIT = 7  # Example anomaly digit for visualization

# Training parameters
BATCH_SIZE = 128  # Number of samples per batch
LEARNING_RATE = 1e-3  # Adam optimizer learning rate
NUM_EPOCHS = 20  # Number of training epochs
LATENT_DIM = 16  # Dimension of latent space (z vector)

# Image parameters
IMAGE_SIZE = 28  # MNIST images are 28x28 pixels
NUM_CHANNELS = 1  # Grayscale images have 1 channel

# Loss weight
KLD_WEIGHT = 0.0005  # Weight for KL divergence term in ELBO loss


# ============================================================================
# DATASET LOADING UTILITIES
# ============================================================================

def read_idx_file(filepath: str) -> np.ndarray:
    """
    Read IDX file format (MNIST binary format).
    
    IDX file format specification:
    - magic number: 4 bytes (determines data type and dimensions)
    - dimensions: variable number of 4-byte integers
    - data: array of values
    
    Args:
        filepath: Path to the IDX file
        
    Returns:
        numpy array containing the data
    """
    with open(filepath, 'rb') as f:
        # Read magic number (first 4 bytes)
        # Format: 0x0000XXYY where XX = data type, YY = number of dimensions
        magic = int.from_bytes(f.read(4), 'big')
        
        # Extract data type (3rd byte)
        data_type = (magic >> 8) & 0xFF
        
        # Extract number of dimensions (4th byte)
        ndim = magic & 0xFF
        
        # Read dimension sizes
        shape = []
        for _ in range(ndim):
            shape.append(int.from_bytes(f.read(4), 'big'))
        
        # Determine numpy dtype based on IDX data type
        # 0x08 = unsigned byte, 0x09 = signed byte, etc.
        if data_type == 0x08:
            dtype = np.uint8
        elif data_type == 0x09:
            dtype = np.int8
        elif data_type == 0x0B:
            dtype = np.int16
        elif data_type == 0x0C:
            dtype = np.int32
        elif data_type == 0x0D:
            dtype = np.float32
        elif data_type == 0x0E:
            dtype = np.float64
        else:
            raise ValueError(f"Unknown data type in IDX file: {data_type}")
        
        # Read the actual data
        data = np.frombuffer(f.read(), dtype=dtype)
        
        # Reshape to the correct dimensions
        data = data.reshape(shape)
        
    return data


class MNISTFromIDX(Dataset):
    """
    Custom MNIST dataset that reads directly from uncompressed IDX files.
    This bypasses torchvision's MNIST loader which expects gzipped files.
    """
    
    def __init__(self, images_path: str, labels_path: str, transform=None, digit_filter=None):
        """
        Load MNIST data from IDX files.
        
        Args:
            images_path: Path to images IDX file (e.g., train-images.idx3-ubyte)
            labels_path: Path to labels IDX file (e.g., train-labels.idx1-ubyte)
            transform: Optional transform to apply
            digit_filter: If specified, only load samples of this digit
        """
        # Read images and labels from IDX files
        self.images = read_idx_file(images_path)  # Shape: (N, 28, 28)
        self.labels = read_idx_file(labels_path)  # Shape: (N,)
        
        # Filter by digit if specified
        if digit_filter is not None:
            # Find indices where label matches the filter
            mask = self.labels == digit_filter
            self.images = self.images[mask]
            self.labels = self.labels[mask]
        
        self.transform = transform
        
    def __len__(self):
        """Return the number of samples."""
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a single sample.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Tuple of (image_tensor, label)
        """
        # Get image and label
        image = self.images[idx]  # Shape: (28, 28)
        label = int(self.labels[idx])
        
        # Convert to float32 and normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Add channel dimension: (28, 28) -> (1, 28, 28)
        image = image[np.newaxis, ...]
        
        # Convert to PyTorch tensor
        image = torch.from_numpy(image)
        
        # Apply transform if specified
        if self.transform:
            image = self.transform(image)
        
        return image, label


def load_mnist_datasets(data_path: str, normal_digit: int = 0):
    """
    Load MNIST dataset from uncompressed IDX binary files.
    
    Args:
        data_path: Path to root folder (should contain MNIST/raw/ subfolder)
        normal_digit: Digit to use for training (normal class)
        
    Returns:
        Tuple of (train_dataset, test_dataset)
    """
    # Construct paths to IDX files
    mnist_raw_path = os.path.join(data_path, "MNIST", "raw")
    
    train_images_path = os.path.join(mnist_raw_path, "train-images.idx3-ubyte")
    train_labels_path = os.path.join(mnist_raw_path, "train-labels.idx1-ubyte")
    test_images_path = os.path.join(mnist_raw_path, "t10k-images.idx3-ubyte")
    test_labels_path = os.path.join(mnist_raw_path, "t10k-labels.idx1-ubyte")
    
    # Verify all files exist
    for filepath in [train_images_path, train_labels_path, test_images_path, test_labels_path]:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Required file not found: {filepath}")
    
    # Load training dataset: ONLY the specified normal digit
    train_dataset = MNISTFromIDX(
        images_path=train_images_path,
        labels_path=train_labels_path,
        transform=None,
        digit_filter=normal_digit  # Filter to only digit 0
    )
    
    # Load test dataset: ALL digits (no filter)
    test_dataset = MNISTFromIDX(
        images_path=test_images_path,
        labels_path=test_labels_path,
        transform=None,
        digit_filter=None  # Keep all digits for testing
    )
    
    return train_dataset, test_dataset


# ============================================================================
# VAE MODEL ARCHITECTURE
# ============================================================================

class ConvVAE(nn.Module):
    """
    Convolutional Variational Autoencoder (VAE) for MNIST.
    
    Architecture:
    - Encoder: Conv layers -> Fully connected -> mu and logvar (latent parameters)
    - Decoder: Fully connected -> Transposed Conv layers -> Reconstructed image
    
    The VAE learns to encode images into a latent space and decode them back,
    while regularizing the latent space to follow a standard normal distribution.
    """
    
    def __init__(self, latent_dim: int = 16):
        """
        Initialize the VAE model.
        
        Args:
            latent_dim: Dimension of the latent space (z vector)
        """
        super(ConvVAE, self).__init__()
        
        self.latent_dim = latent_dim
        
        # ============ ENCODER ============
        # Input: (batch, 1, 28, 28)
        
        # First convolutional block
        self.enc_conv1 = nn.Conv2d(
            in_channels=1,      # Grayscale input (1 channel)
            out_channels=32,    # Output 32 feature maps
            kernel_size=3,      # 3x3 convolution kernel
            stride=2,           # Stride of 2 reduces spatial dimensions by half
            padding=1           # Padding to maintain size relationships
        )  # Output: (batch, 32, 14, 14)
        
        # Second convolutional block
        self.enc_conv2 = nn.Conv2d(
            in_channels=32,     # Input from previous layer
            out_channels=64,    # Output 64 feature maps
            kernel_size=3,      # 3x3 convolution kernel
            stride=2,           # Stride of 2 reduces spatial dimensions by half
            padding=1           # Padding
        )  # Output: (batch, 64, 7, 7)
        
        # Third convolutional block
        self.enc_conv3 = nn.Conv2d(
            in_channels=64,     # Input from previous layer
            out_channels=64,    # Output 64 feature maps
            kernel_size=3,      # 3x3 convolution kernel
            stride=1,           # Stride of 1 maintains spatial dimensions
            padding=1           # Padding
        )  # Output: (batch, 64, 7, 7)
        
        # Calculate flattened dimension: 64 channels * 7 * 7 = 3136
        self.flatten_dim = 64 * 7 * 7
        
        # Fully connected layers to produce latent parameters
        # mu (mean) and logvar (log variance) define the latent distribution
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)
        
        # ============ DECODER ============
        # Input: latent vector z of size latent_dim
        
        # Fully connected layer to expand latent vector back to feature map size
        self.dec_fc = nn.Linear(latent_dim, self.flatten_dim)
        
        # First transposed convolutional block (upsampling)
        self.dec_conv1 = nn.ConvTranspose2d(
            in_channels=64,     # Input channels
            out_channels=64,    # Output channels
            kernel_size=3,      # 3x3 kernel
            stride=1,           # No upsampling in this layer
            padding=1           # Padding
        )  # Output: (batch, 64, 7, 7)
        
        # Second transposed convolutional block (upsampling)
        self.dec_conv2 = nn.ConvTranspose2d(
            in_channels=64,     # Input channels
            out_channels=32,    # Output channels
            kernel_size=3,      # 3x3 kernel
            stride=2,           # Stride 2 doubles spatial dimensions
            padding=1,          # Padding
            output_padding=1    # Ensures output size is exactly doubled
        )  # Output: (batch, 32, 14, 14)
        
        # Third transposed convolutional block (upsampling to original size)
        self.dec_conv3 = nn.ConvTranspose2d(
            in_channels=32,     # Input channels
            out_channels=1,     # Output 1 channel (grayscale)
            kernel_size=3,      # 3x3 kernel
            stride=2,           # Stride 2 doubles spatial dimensions
            padding=1,          # Padding
            output_padding=1    # Ensures output size is exactly doubled
        )  # Output: (batch, 1, 28, 28)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input images to latent parameters (mu and logvar).
        
        Args:
            x: Input images of shape (batch, 1, 28, 28)
            
        Returns:
            Tuple of (mu, logvar) each of shape (batch, latent_dim)
        """
        # Apply first conv layer with ReLU activation
        h = F.relu(self.enc_conv1(x))  # (batch, 32, 14, 14)
        
        # Apply second conv layer with ReLU activation
        h = F.relu(self.enc_conv2(h))  # (batch, 64, 7, 7)
        
        # Apply third conv layer with ReLU activation
        h = F.relu(self.enc_conv3(h))  # (batch, 64, 7, 7)
        
        # Flatten the feature maps to a vector
        h = h.view(-1, self.flatten_dim)  # (batch, 3136)
        
        # Compute mu (mean of latent distribution)
        mu = self.fc_mu(h)  # (batch, latent_dim)
        
        # Compute logvar (log variance of latent distribution)
        logvar = self.fc_logvar(h)  # (batch, latent_dim)
        
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + sigma * epsilon
        where epsilon ~ N(0, 1) and sigma = exp(0.5 * logvar)
        
        This allows gradients to flow through the sampling process.
        
        Args:
            mu: Mean of latent distribution, shape (batch, latent_dim)
            logvar: Log variance of latent distribution, shape (batch, latent_dim)
            
        Returns:
            Sampled latent vector z of shape (batch, latent_dim)
        """
        # Compute standard deviation from log variance
        # std = exp(0.5 * logvar) = exp(log(sigma)) = sigma
        std = torch.exp(0.5 * logvar)
        
        # Sample epsilon from standard normal distribution
        # Same shape as mu and std
        eps = torch.randn_like(std)
        
        # Reparameterization: z = mu + sigma * epsilon
        z = mu + eps * std
        
        return z
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to reconstructed image.
        
        Args:
            z: Latent vector of shape (batch, latent_dim)
            
        Returns:
            Reconstructed image of shape (batch, 1, 28, 28)
        """
        # Expand latent vector to feature map size
        h = F.relu(self.dec_fc(z))  # (batch, 3136)
        
        # Reshape to spatial dimensions
        h = h.view(-1, 64, 7, 7)  # (batch, 64, 7, 7)
        
        # Apply first transposed conv layer with ReLU activation
        h = F.relu(self.dec_conv1(h))  # (batch, 64, 7, 7)
        
        # Apply second transposed conv layer with ReLU activation
        h = F.relu(self.dec_conv2(h))  # (batch, 32, 14, 14)
        
        # Apply third transposed conv layer with sigmoid activation
        # Sigmoid ensures output is in range [0, 1] (normalized pixel values)
        recon_x = torch.sigmoid(self.dec_conv3(h))  # (batch, 1, 28, 28)
        
        return recon_x
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through the entire VAE.
        
        Args:
            x: Input images of shape (batch, 1, 28, 28)
            
        Returns:
            Tuple of (reconstructed_image, mu, logvar)
        """
        # Encode input to latent parameters
        mu, logvar = self.encode(x)
        
        # Sample latent vector using reparameterization trick
        z = self.reparameterize(mu, logvar)
        
        # Decode latent vector to reconstructed image
        recon_x = self.decode(z)
        
        return recon_x, mu, logvar


# ============================================================================
# LOSS FUNCTION (ELBO)
# ============================================================================

def vae_loss(recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, 
             logvar: torch.Tensor, kld_weight: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute the VAE loss: ELBO = Reconstruction Loss + KL Divergence.
    
    The VAE is trained to maximize the Evidence Lower Bound (ELBO):
    ELBO = E[log p(x|z)] - KL(q(z|x) || p(z))
    
    In practice, we minimize the negative ELBO:
    Loss = -ELBO = Reconstruction Loss + KL Divergence
    
    Args:
        recon_x: Reconstructed images, shape (batch, 1, 28, 28)
        x: Original images, shape (batch, 1, 28, 28)
        mu: Mean of latent distribution, shape (batch, latent_dim)
        logvar: Log variance of latent distribution, shape (batch, latent_dim)
        kld_weight: Weight for KL divergence term (beta in beta-VAE)
        
    Returns:
        Tuple of (total_loss, reconstruction_loss, kl_divergence)
    """
    # Reconstruction Loss: Binary Cross Entropy (BCE)
    # BCE is suitable for images normalized to [0, 1]
    # reduction='sum' sums over all pixels and all samples in batch
    recon_loss = F.binary_cross_entropy(
        recon_x.view(-1, IMAGE_SIZE * IMAGE_SIZE),  # Flatten to (batch, 784)
        x.view(-1, IMAGE_SIZE * IMAGE_SIZE),        # Flatten to (batch, 784)
        reduction='sum'
    )
    
    # KL Divergence: KL(q(z|x) || p(z))
    # For Gaussian distributions:
    # KL(N(mu, sigma^2) || N(0, 1)) = 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    # Since logvar = log(sigma^2), we have:
    # KL = 0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    # Total loss: Reconstruction + weighted KL divergence
    # The weight allows balancing between reconstruction quality and latent regularization
    total_loss = recon_loss + kld_weight * kl_div
    
    return total_loss, recon_loss, kl_div


# ============================================================================
# RECONSTRUCTION ERROR COMPUTATION (FOR ANOMALY DETECTION)
# ============================================================================

def compute_reconstruction_error(model: nn.Module, data_loader: DataLoader, 
                                 device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute reconstruction error (MSE) for each sample in the dataset.
    
    The reconstruction error is used as an anomaly score:
    - Low error: Normal sample (well-reconstructed)
    - High error: Anomaly (poorly reconstructed)
    
    Args:
        model: Trained VAE model
        data_loader: DataLoader for the dataset
        device: Device to run computation on (CUDA)
        
    Returns:
        Tuple of (errors, labels) as numpy arrays
    """
    model.eval()  # Set model to evaluation mode (disables dropout, etc.)
    
    errors = []  # List to store reconstruction errors
    labels = []  # List to store true labels
    
    # Disable gradient computation for efficiency
    with torch.no_grad():
        for images, lbls in data_loader:
            # Move data to GPU
            images = images.to(device)
            
            # Forward pass through VAE
            recon_images, _, _ = model(images)
            
            # Compute Mean Squared Error (MSE) for each image
            # MSE = mean((x - x_recon)^2) across all pixels
            mse = F.mse_loss(recon_images, images, reduction='none')  # (batch, 1, 28, 28)
            
            # Average MSE over all pixels for each image
            mse = mse.view(mse.size(0), -1).mean(dim=1)  # (batch,)
            
            # Store errors and labels
            errors.append(mse.cpu().numpy())
            labels.append(lbls.numpy())
    
    # Concatenate all batches
    errors = np.concatenate(errors)
    labels = np.concatenate(labels)
    
    return errors, labels


# ============================================================================
# TRAINING FUNCTION
# ============================================================================

def train_vae(model: nn.Module, train_loader: DataLoader, optimizer: torch.optim.Optimizer, 
              epoch: int, device: torch.device) -> float:
    """
    Train the VAE for one epoch.
    
    Args:
        model: VAE model to train
        train_loader: DataLoader for training data
        optimizer: Optimizer (Adam)
        epoch: Current epoch number (for logging)
        device: Device to train on (CUDA)
        
    Returns:
        Average loss for the epoch
    """
    model.train()  # Set model to training mode
    
    train_loss = 0.0  # Accumulator for total loss
    
    # Iterate over batches
    for batch_idx, (images, _) in enumerate(train_loader):
        # Move images to GPU
        images = images.to(device)
        
        # Zero the gradients from previous iteration
        optimizer.zero_grad()
        
        # Forward pass
        recon_images, mu, logvar = model(images)
        
        # Compute loss
        loss, recon_loss, kl_div = vae_loss(recon_images, images, mu, logvar, KLD_WEIGHT)
        
        # Backward pass: compute gradients
        loss.backward()
        
        # Update weights
        optimizer.step()
        
        # Accumulate loss
        train_loss += loss.item()
        
        # Print progress every 50 batches
        if batch_idx % 50 == 0:
            print(f'Epoch {epoch} [{batch_idx * len(images)}/{len(train_loader.dataset)}] '
                  f'Loss: {loss.item() / len(images):.4f} '
                  f'(Recon: {recon_loss.item() / len(images):.4f}, '
                  f'KLD: {kl_div.item() / len(images):.4f})')
    
    # Return average loss per sample
    avg_loss = train_loss / len(train_loader.dataset)
    return avg_loss


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_reconstruction_comparison(model: nn.Module, dataset: Dataset, digit: int, 
                                   num_samples: int, device: torch.device, 
                                   save_path: str):
    """
    Plot a comparison grid of original vs reconstructed images for a specific digit.
    
    Args:
        model: Trained VAE model
        dataset: Dataset to sample from
        digit: Digit class to visualize
        num_samples: Number of samples to show in the grid
        device: Device to run computation on
        save_path: Path to save the figure
    """
    model.eval()
    
    # Find indices of samples with the specified digit
    indices = [i for i in range(len(dataset)) if dataset[i][1] == digit]
    
    # Limit to num_samples
    indices = indices[:num_samples]
    
    if len(indices) == 0:
        print(f"No samples found for digit {digit}")
        return
    
    # Collect original images
    originals = []
    for idx in indices:
        img, _ = dataset[idx]
        originals.append(img)
    
    # Stack into batch
    originals = torch.stack(originals).to(device)
    
    # Get reconstructions
    with torch.no_grad():
        reconstructions, _, _ = model(originals)
    
    # Move to CPU for visualization
    originals = originals.cpu()
    reconstructions = reconstructions.cpu()
    
    # Create figure with two rows: original and reconstructed
    fig, axes = plt.subplots(2, num_samples, figsize=(num_samples * 1.5, 3))
    
    for i in range(num_samples):
        # Original image
        axes[0, i].imshow(originals[i].squeeze(), cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=10)
        
        # Reconstructed image
        axes[1, i].imshow(reconstructions[i].squeeze(), cmap='gray')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=10)
    
    plt.suptitle(f'Digit {digit}: Original vs Reconstructed', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved comparison for digit {digit} to {save_path}")
    plt.close()


def plot_reconstruction_error_histogram(errors_normal: np.ndarray, errors_anomaly: np.ndarray, 
                                        save_path: str):
    """
    Plot histogram comparing reconstruction errors for normal vs anomaly samples.
    
    Args:
        errors_normal: Reconstruction errors for normal class (digit 0)
        errors_anomaly: Reconstruction errors for anomaly classes (digits 1-9)
        save_path: Path to save the figure
    """
    plt.figure(figsize=(10, 6))
    
    # Plot histogram for normal samples (digit 0)
    plt.hist(errors_normal, bins=50, alpha=0.6, label=f'Normal (Digit 0)', 
             color='blue', edgecolor='black')
    
    # Plot histogram for anomaly samples (digits 1-9)
    plt.hist(errors_anomaly, bins=50, alpha=0.6, label=f'Anomaly (Digits 1-9)', 
             color='red', edgecolor='black')
    
    plt.xlabel('Reconstruction Error (MSE)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Reconstruction Error Distribution: Normal vs Anomaly', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved error histogram to {save_path}")
    plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    
    print("=" * 70)
    print("VAE ANOMALY DETECTION ON MNIST")
    print("=" * 70)
    print()
    
    # Create output directory for saving results
    os.makedirs("output", exist_ok=True)
    
    # ========== STEP 1: LOAD DATA ==========
    print("STEP 1: Loading MNIST dataset...")
    print(f"  Data path: {DATA_PATH}")
    print(f"  Training on: Digit {NORMAL_DIGIT} only (Normal class)")
    print(f"  Testing on: All digits 0-9")
    print()
    
    try:
        # Load MNIST datasets from uncompressed IDX binary files
        # Training: Only digit 0 (normal class)
        # Testing: All digits 0-9
        train_dataset, test_dataset = load_mnist_datasets(DATA_PATH, normal_digit=NORMAL_DIGIT)
        
        print(f"✓ Training samples (digit {NORMAL_DIGIT}): {len(train_dataset)}")
        print(f"✓ Test samples (all digits): {len(test_dataset)}")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("\nPlease ensure your data folder structure is:")
        print("  data/")
        print("    MNIST/")
        print("      raw/")
        print("        - train-images.idx3-ubyte")
        print("        - train-labels.idx1-ubyte")
        print("        - t10k-images.idx3-ubyte")
        print("        - t10k-labels.idx1-ubyte")
        return
    except Exception as e:
        print(f"\n❌ ERROR loading MNIST dataset: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                           num_workers=0, pin_memory=True)
    
    print()
    
    # ========== STEP 2: CREATE MODEL ==========
    print("STEP 2: Creating VAE model...")
    print(f"  Latent dimension: {LATENT_DIM}")
    print(f"  Architecture: Convolutional VAE")
    print()
    
    # Initialize model and move to GPU
    model = ConvVAE(latent_dim=LATENT_DIM).to(device)
    
    # Print model architecture summary
    print("Model Architecture:")
    print(model)
    print()
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()
    
    # ========== STEP 3: SETUP OPTIMIZER ==========
    print("STEP 3: Setting up optimizer...")
    print(f"  Optimizer: Adam")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  KLD weight: {KLD_WEIGHT}")
    print()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # ========== STEP 4: TRAIN MODEL ==========
    print("STEP 4: Training VAE...")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print()
    
    for epoch in range(1, NUM_EPOCHS + 1):
        avg_loss = train_vae(model, train_loader, optimizer, epoch, device)
        print(f'====> Epoch {epoch} Average loss: {avg_loss:.4f}\n')
    
    print("✓ Training completed!")
    print()
    
    # ========== STEP 5: SAVE MODEL ==========
    model_path = "output/vae_model.pth"
    torch.save(model.state_dict(), model_path)
    print(f"✓ Model saved to {model_path}")
    print()
    
    # ========== STEP 6: COMPUTE RECONSTRUCTION ERRORS ==========
    print("STEP 6: Computing reconstruction errors for anomaly detection...")
    
    errors, labels = compute_reconstruction_error(model, test_loader, device)
    
    # Separate errors for normal (digit 0) and anomaly (digits 1-9)
    errors_normal = errors[labels == NORMAL_DIGIT]
    errors_anomaly = errors[labels != NORMAL_DIGIT]
    
    print(f"  Normal samples (digit {NORMAL_DIGIT}): {len(errors_normal)}")
    print(f"    Mean error: {errors_normal.mean():.6f}")
    print(f"    Std error: {errors_normal.std():.6f}")
    print()
    print(f"  Anomaly samples (digits 1-9): {len(errors_anomaly)}")
    print(f"    Mean error: {errors_anomaly.mean():.6f}")
    print(f"    Std error: {errors_anomaly.std():.6f}")
    print()
    
    # ========== STEP 7: VISUALIZATIONS ==========
    print("STEP 7: Creating visualizations...")
    
    # Plot histogram of reconstruction errors
    plot_reconstruction_error_histogram(
        errors_normal, 
        errors_anomaly, 
        "output/reconstruction_error_histogram.png"
    )
    
    # Plot reconstruction comparison for digit 0 (normal)
    plot_reconstruction_comparison(
        model, 
        test_dataset, 
        digit=NORMAL_DIGIT, 
        num_samples=10, 
        device=device,
        save_path="output/reconstruction_digit_0.png"
    )
    
    # Plot reconstruction comparison for digit 7 (anomaly)
    plot_reconstruction_comparison(
        model, 
        test_dataset, 
        digit=ANOMALY_DIGIT, 
        num_samples=10, 
        device=device,
        save_path="output/reconstruction_digit_7.png"
    )
    
    print()
    print("=" * 70)
    print("ANOMALY DETECTION RESULTS")
    print("=" * 70)
    print(f"The VAE was trained ONLY on digit {NORMAL_DIGIT}.")
    print(f"Reconstruction error for digit {NORMAL_DIGIT}: {errors_normal.mean():.6f} ± {errors_normal.std():.6f}")
    print(f"Reconstruction error for other digits: {errors_anomaly.mean():.6f} ± {errors_anomaly.std():.6f}")
    print()
    print("KEY INSIGHT:")
    print(f"  Anomaly digits have {errors_anomaly.mean() / errors_normal.mean():.2f}x higher reconstruction error!")
    print("  This demonstrates the model fails to reconstruct unseen digit patterns.")
    print()
    print("All visualizations saved to 'output/' directory:")
    print("  - reconstruction_error_histogram.png")
    print("  - reconstruction_digit_0.png (Normal - should be well reconstructed)")
    print("  - reconstruction_digit_7.png (Anomaly - should be poorly reconstructed)")
    print("=" * 70)


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
