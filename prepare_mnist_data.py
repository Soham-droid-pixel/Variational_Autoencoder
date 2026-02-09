"""
MNIST Dataset Preparation Script
==================================
This script downloads the MNIST dataset using torchvision and converts it
to a CSV format with labels (label, pixel0, pixel1, ..., pixel783).
"""

import torch
from torchvision import datasets
import pandas as pd
import numpy as np
import os

def download_and_prepare_mnist():
    """
    Download MNIST dataset and convert to CSV format with labels.
    Format: label, pixel0, pixel1, ..., pixel783
    """
    print("Downloading MNIST dataset...")
    
    # Download MNIST training data
    # download=True will download if not already present
    mnist_train = datasets.MNIST(
        root='./mnist_raw',  # Directory to save raw data
        train=True,          # Get training set
        download=True        # Download if not present
    )
    
    # Download MNIST test data
    mnist_test = datasets.MNIST(
        root='./mnist_raw',
        train=False,         # Get test set
        download=True
    )
    
    print(f"✓ Downloaded {len(mnist_train)} training samples")
    print(f"✓ Downloaded {len(mnist_test)} test samples")
    
    # Combine train and test for a complete dataset
    all_images = []
    all_labels = []
    
    # Process all samples
    print("\nProcessing images...")
    for dataset in [mnist_train, mnist_test]:
        for img, label in dataset:
            # Convert PIL image to numpy array and flatten
            img_array = np.array(img).flatten()  # 28x28 -> 784
            all_images.append(img_array)
            all_labels.append(label)
    
    # Convert to numpy arrays
    all_images = np.array(all_images)  # Shape: (70000, 784)
    all_labels = np.array(all_labels)  # Shape: (70000,)
    
    print(f"✓ Processed {len(all_labels)} total samples")
    
    # Create DataFrame with proper column names
    print("\nCreating CSV file...")
    
    # Column names: label, pixel0, pixel1, ..., pixel783
    column_names = ['label'] + [f'pixel{i}' for i in range(784)]
    
    # Combine labels and images
    data = np.column_stack([all_labels, all_images])
    
    # Create DataFrame
    df = pd.DataFrame(data, columns=column_names)
    
    # Ensure label column is integer
    df['label'] = df['label'].astype(int)
    
    # Save to CSV
    output_path = 'data/mnist_dataset.csv'
    os.makedirs('data', exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"✓ Saved dataset to {output_path}")
    print(f"  Format: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Columns: label, pixel0, pixel1, ..., pixel783")
    
    # Print dataset statistics
    print("\nDataset statistics:")
    print(df['label'].value_counts().sort_index())
    
    print("\n✓ Dataset preparation complete!")
    print(f"  You can now run: python vae_anomaly_detection.py")

if __name__ == "__main__":
    download_and_prepare_mnist()
