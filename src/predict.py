"""
Prediction and Visualization for Brain Tumor Segmentation

Provides utilities for:
- Loading trained models
- Running inference on single images
- Visualizing predictions with mask overlays
"""

import os
import sys
import argparse
import numpy as np
import torch
import h5py
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.model import UNet
from src.metrics import evaluate_batch


def load_model(checkpoint_path, device=None):
    """
    Load a trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on
    
    Returns:
        model: Loaded U-Net model in eval mode
    """
    if device is None:
        device = config.DEVICE
    
    model = UNet(n_channels=config.IN_CHANNELS, n_classes=config.OUT_CHANNELS)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"Model loaded from {checkpoint_path}")
    print(f"Best validation Dice: {checkpoint.get('best_val_dice', 'N/A'):.4f}")
    
    return model


def load_h5_image(file_path):
    """
    Load image and mask from H5 file.
    
    Args:
        file_path: Path to H5 file
    
    Returns:
        image: MRI image array (H, W, C)
        mask: Ground truth mask (H, W)
    """
    with h5py.File(file_path, 'r') as f:
        image = np.array(f['image']).astype(np.float32)
        mask = np.array(f['mask']).astype(np.float32)
    
    # Normalize image
    if image.max() > 0:
        image = image / image.max()
    
    # Convert mask to binary (handle 3-channel masks)
    if len(mask.shape) == 3:
        mask = (mask.sum(axis=-1) > 0).astype(np.float32)
    else:
        mask = (mask > 0).astype(np.float32)
    
    return image, mask


def preprocess_image(image, target_size=None):
    """
    Preprocess image for model input.
    
    Args:
        image: Image array (H, W, C)
        target_size: Target size for resizing (default from config)
    
    Returns:
        tensor: Preprocessed tensor (1, C, H, W)
    """
    if target_size is None:
        target_size = config.IMAGE_SIZE
    
    # Resize if needed
    if image.shape[0] != target_size:
        image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    
    # Convert to tensor and add batch dimension
    # (H, W, C) -> (C, H, W) -> (1, C, H, W)
    tensor = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0)
    return tensor


@torch.no_grad()
def predict(model, image, device=None, threshold=0.5):
    """
    Run prediction on a single image.
    
    Args:
        model: Trained U-Net model
        image: Image array (H, W, C) or tensor (1, C, H, W)
        device: Device to run on
        threshold: Probability threshold for binarization
    
    Returns:
        pred_mask: Predicted binary mask (H, W)
        pred_prob: Prediction probabilities (H, W)
    """
    if device is None:
        device = config.DEVICE
    
    # Preprocess if numpy array
    if isinstance(image, np.ndarray):
        image = preprocess_image(image)
    
    image = image.to(device)
    
    # Run inference
    output = model(image)
    
    # Convert to numpy
    pred_prob = output.squeeze().cpu().numpy()
    pred_mask = (pred_prob > threshold).astype(np.float32)
    
    return pred_mask, pred_prob


def visualize_prediction(image, ground_truth, prediction, probability=None, 
                         save_path=None, title=None):
    """
    Visualize prediction with mask overlay.
    
    Args:
        image: Original MRI image (H, W, C) or (H, W)
        ground_truth: Ground truth mask (H, W)
        prediction: Predicted mask (H, W)
        probability: Prediction probability map (H, W)
        save_path: Path to save the visualization
        title: Title for the plot
    """
    # Handle single channel images
    if len(image.shape) == 3:
        # Use first channel or average
        display_image = image[:, :, 0] if image.shape[2] > 0 else image
    else:
        display_image = image
    
    # Create figure
    n_cols = 4 if probability is not None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
    
    # Original image
    axes[0].imshow(display_image, cmap='gray')
    axes[0].set_title('MRI Scan')
    axes[0].axis('off')
    
    # Ground truth
    axes[1].imshow(display_image, cmap='gray')
    axes[1].imshow(ground_truth, cmap='Reds', alpha=0.5)
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    
    # Prediction
    axes[2].imshow(display_image, cmap='gray')
    axes[2].imshow(prediction, cmap='Blues', alpha=0.5)
    axes[2].set_title('Prediction')
    axes[2].axis('off')
    
    # Probability map
    if probability is not None:
        im = axes[3].imshow(probability, cmap='hot', vmin=0, vmax=1)
        axes[3].set_title('Probability Map')
        axes[3].axis('off')
        plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
    
    if title:
        fig.suptitle(title, fontsize=14)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_overlay(image, prediction, save_path=None, alpha=0.4):
    """
    Create a clean overlay visualization of tumor prediction.
    
    Args:
        image: Original MRI image
        prediction: Predicted tumor mask
        save_path: Path to save the visualization
        alpha: Transparency of the overlay
    """
    if len(image.shape) == 3:
        display_image = image[:, :, 0]
    else:
        display_image = image
    
    # Create RGB image
    rgb = np.stack([display_image] * 3, axis=-1)
    
    # Create colored overlay (red for tumor)
    overlay = np.zeros_like(rgb)
    overlay[:, :, 0] = prediction  # Red channel
    
    # Blend
    blended = rgb * (1 - alpha * prediction[:, :, np.newaxis]) + \
              overlay * alpha
    blended = np.clip(blended, 0, 1)
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    axes[0].imshow(display_image, cmap='gray')
    axes[0].set_title('Original MRI')
    axes[0].axis('off')
    
    axes[1].imshow(blended)
    axes[1].set_title('Tumor Segmentation')
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Overlay saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def run_inference_on_sample(model, h5_path, output_dir=None, device=None):
    """
    Run complete inference pipeline on a single H5 file.
    
    Args:
        model: Trained model
        h5_path: Path to H5 file
        output_dir: Directory to save outputs
        device: Device to run on
    
    Returns:
        metrics: Dictionary of evaluation metrics
    """
    # Load data
    image_orig, ground_truth_orig = load_h5_image(h5_path)
    
    # Store original for visualization
    display_image = image_orig.copy()
    display_gt = ground_truth_orig.copy()
    
    # Resize for model if needed
    target_size = config.IMAGE_SIZE
    if image_orig.shape[0] != target_size:
        image_resized = cv2.resize(image_orig, (target_size, target_size), 
                                    interpolation=cv2.INTER_LINEAR)
        gt_resized = cv2.resize(ground_truth_orig, (target_size, target_size), 
                                 interpolation=cv2.INTER_NEAREST)
    else:
        image_resized = image_orig
        gt_resized = ground_truth_orig
    
    # Predict on resized
    pred_mask, pred_prob = predict(model, image_resized, device)
    
    # Calculate metrics (on resized)
    pred_tensor = torch.from_numpy(pred_prob).unsqueeze(0).unsqueeze(0)
    gt_tensor = torch.from_numpy(gt_resized).unsqueeze(0).unsqueeze(0)
    metrics = evaluate_batch(pred_tensor, gt_tensor)
    
    # Resize prediction back for visualization
    if image_orig.shape[0] != target_size:
        pred_mask_vis = cv2.resize(pred_mask, (image_orig.shape[1], image_orig.shape[0]), 
                                    interpolation=cv2.INTER_NEAREST)
        pred_prob_vis = cv2.resize(pred_prob, (image_orig.shape[1], image_orig.shape[0]), 
                                    interpolation=cv2.INTER_LINEAR)
    else:
        pred_mask_vis = pred_mask
        pred_prob_vis = pred_prob
    
    # Visualize
    filename = os.path.splitext(os.path.basename(h5_path))[0]
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
        # Full visualization
        visualize_prediction(
            display_image, display_gt, pred_mask_vis, pred_prob_vis,
            save_path=os.path.join(output_dir, f"{filename}_prediction.png"),
            title=f"Dice: {metrics['dice']:.4f}, IoU: {metrics['iou']:.4f}"
        )
        
        # Clean overlay
        visualize_overlay(
            display_image, pred_mask_vis,
            save_path=os.path.join(output_dir, f"{filename}_overlay.png")
        )
    
    return metrics


def main(args):
    """Main prediction function."""
    
    # Load model
    model = load_model(args.model_path)
    
    # Run inference
    print(f"\nRunning inference on {args.input}...")
    
    metrics = run_inference_on_sample(
        model=model,
        h5_path=args.input,
        output_dir=args.output_dir
    )
    
    print("\nMetrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Brain Tumor Segmentation Inference")
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--input', type=str, required=True,
                        help='Path to input H5 file')
    parser.add_argument('--output_dir', type=str, default=config.PRED_DIR,
                        help='Directory to save output visualizations')
    
    args = parser.parse_args()
    main(args)
