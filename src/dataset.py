"""
Dataset class for loading and preprocessing BraTS2020 MRI data
"""

import os
import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import random
import cv2
from scipy.ndimage import gaussian_filter, map_coordinates

from . import config


class BrainTumorDataset(Dataset):
    """
    PyTorch Dataset for brain tumor segmentation from BraTS2020.
    
    Each H5 file contains:
    - 'image': MRI scan with multiple modalities (shape: 240x240x4)
    - 'mask': Segmentation mask with tumor labels (shape: 240x240x3)
    
    Args:
        file_paths: List of paths to H5 files
        augment: Whether to apply data augmentation
        target_size: Target image size (default from config)
    """
    
    def __init__(self, file_paths, augment=False, target_size=None):
        self.file_paths = file_paths
        self.augment = augment
        self.target_size = target_size or config.IMAGE_SIZE
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        # Load H5 file
        file_path = self.file_paths[idx]
        
        with h5py.File(file_path, 'r') as f:
            # Load image and mask
            image = np.array(f['image'])  # Shape: (240, 240, 4)
            mask = np.array(f['mask'])    # Shape: (240, 240, 3)
        
        # Convert to float32
        image = image.astype(np.float32)
        mask = mask.astype(np.float32)
        
        # Normalize image to [0, 1]
        if image.max() > 0:
            image = image / image.max()
        
        # Convert mask to binary (0 = healthy, 1 = tumor)
        # Mask has 3 channels for different tumor regions
        # Combine all channels: any non-zero value is tumor
        if len(mask.shape) == 3:
            mask = (mask.sum(axis=-1) > 0).astype(np.float32)
        else:
            mask = (mask > 0).astype(np.float32)
        
        # Resize if needed
        if self.target_size != 240:
            image = cv2.resize(image, (self.target_size, self.target_size), 
                              interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (self.target_size, self.target_size), 
                             interpolation=cv2.INTER_NEAREST)
        
        # Apply augmentation
        if self.augment:
            image, mask = self._augment(image, mask)
        
        # Convert to PyTorch tensors
        # Image: (H, W, C) -> (C, H, W)
        image = torch.from_numpy(image.transpose(2, 0, 1))
        # Mask: (H, W) -> (1, H, W)
        mask = torch.from_numpy(mask).unsqueeze(0)
        
        return image, mask
    
    def _augment(self, image, mask):
        """Apply random augmentations to image and mask."""
        
        # Random horizontal flip
        if random.random() < config.FLIP_PROB:
            image = np.flip(image, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
        
        # Random vertical flip
        if random.random() < config.FLIP_PROB:
            image = np.flip(image, axis=0).copy()
            mask = np.flip(mask, axis=0).copy()
        
        # Random rotation (90 degrees)
        if random.random() < config.ROTATE_PROB:
            k = random.choice([1, 2, 3])  # 90, 180, 270 degrees
            image = np.rot90(image, k, axes=(0, 1)).copy()
            mask = np.rot90(mask, k, axes=(0, 1)).copy()
        
        # Random brightness adjustment
        brightness = random.uniform(*config.BRIGHTNESS_RANGE)
        image = np.clip(image * brightness, 0, 1)
        
        # === ENHANCED AUGMENTATIONS ===
        
        # Gaussian noise (30% probability)
        if random.random() < 0.3:
            noise = np.random.normal(0, 0.02, image.shape).astype(np.float32)
            image = np.clip(image + noise, 0, 1)
        
        # Gaussian blur (20% probability)
        if random.random() < 0.2:
            sigma = random.uniform(0.5, 1.5)
            for c in range(image.shape[-1]):
                image[:, :, c] = gaussian_filter(image[:, :, c], sigma=sigma)
        
        # Contrast adjustment (30% probability)
        if random.random() < 0.3:
            contrast_factor = random.uniform(0.8, 1.2)
            mean = image.mean()
            image = np.clip((image - mean) * contrast_factor + mean, 0, 1)
        
        # Elastic deformation (20% probability) - powerful for medical imaging
        if random.random() < 0.2:
            image, mask = self._elastic_transform(image, mask)
        
        return image, mask
    
    def _elastic_transform(self, image, mask, alpha=50, sigma=5):
        """Apply elastic deformation to image and mask."""
        shape = image.shape[:2]
        
        # Random displacement fields
        dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
        dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
        
        # Create meshgrid
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = (y + dy).flatten(), (x + dx).flatten()
        
        # Apply to each channel of image
        transformed_image = np.zeros_like(image)
        for c in range(image.shape[-1]):
            transformed_image[:, :, c] = map_coordinates(
                image[:, :, c], indices, order=1, mode='reflect'
            ).reshape(shape)
        
        # Apply to mask (use order=0 for nearest neighbor)
        transformed_mask = map_coordinates(
            mask, indices, order=0, mode='reflect'
        ).reshape(shape)
        
        return transformed_image, transformed_mask


def get_data_loaders(metadata_csv=None, data_dir=None, batch_size=None, num_workers=4):
    """
    Create train, validation, and test data loaders.
    
    Args:
        metadata_csv: Path to metadata CSV file
        data_dir: Path to directory containing H5 files
        batch_size: Batch size for data loaders
        num_workers: Number of workers for data loading
    
    Returns:
        train_loader, val_loader, test_loader
    """
    
    if metadata_csv is None:
        metadata_csv = config.METADATA_CSV
    if data_dir is None:
        data_dir = config.DATA_DIR
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    
    # Load metadata
    df = pd.read_csv(metadata_csv)
    
    # Filter for slices with tumors (target=1) and healthy slices
    # Get balanced dataset
    tumor_slices = df[df['target'] == 1]['slice_path'].tolist()
    healthy_slices = df[df['target'] == 0]['slice_path'].tolist()
    
    # Balance the dataset - take equal number of tumor and healthy slices
    min_samples = min(len(tumor_slices), len(healthy_slices))
    random.seed(config.RANDOM_SEED)
    tumor_slices = random.sample(tumor_slices, min_samples)
    healthy_slices = random.sample(healthy_slices, min_samples)
    
    all_slices = tumor_slices + healthy_slices
    
    # Convert relative paths to absolute paths
    file_paths = []
    for rel_path in all_slices:
        # Extract filename from the relative path
        filename = os.path.basename(rel_path)
        abs_path = os.path.join(data_dir, filename)
        if os.path.exists(abs_path):
            file_paths.append(abs_path)
    
    # Limit samples in debug mode
    if config.DEBUG_MODE and len(file_paths) > config.DEBUG_SAMPLES:
        random.shuffle(file_paths)
        file_paths = file_paths[:config.DEBUG_SAMPLES]
        print(f"DEBUG MODE: Limited to {len(file_paths)} samples")
    else:
        print(f"Found {len(file_paths)} valid H5 files")
    
    # Split into train, val, test
    train_paths, temp_paths = train_test_split(
        file_paths, 
        test_size=(1 - config.TRAIN_RATIO),
        random_state=config.RANDOM_SEED
    )
    
    val_ratio_adjusted = config.VAL_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
    val_paths, test_paths = train_test_split(
        temp_paths,
        test_size=(1 - val_ratio_adjusted),
        random_state=config.RANDOM_SEED
    )
    
    print(f"Train: {len(train_paths)}, Val: {len(val_paths)}, Test: {len(test_paths)}")
    
    # Create datasets
    train_dataset = BrainTumorDataset(train_paths, augment=config.AUGMENT_TRAIN)
    val_dataset = BrainTumorDataset(val_paths, augment=False)
    test_dataset = BrainTumorDataset(test_paths, augment=False)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False  # Disabled for CPU
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the dataset
    print("Testing data loading...")
    train_loader, val_loader, test_loader = get_data_loaders(num_workers=0)
    
    # Get a sample batch
    images, masks = next(iter(train_loader))
    print(f"Image batch shape: {images.shape}")
    print(f"Mask batch shape: {masks.shape}")
    print(f"Image value range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"Mask unique values: {torch.unique(masks)}")
