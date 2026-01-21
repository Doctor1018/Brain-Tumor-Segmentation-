"""
Evaluation metrics for Brain Tumor Segmentation
"""

import torch
import numpy as np


def dice_coefficient(pred, target, smooth=1.0, threshold=0.5):
    """
    Calculate Dice Coefficient (F1 Score for segmentation).
    
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    
    Args:
        pred: Predicted mask (probabilities), shape: (N, 1, H, W)
        target: Ground truth mask, shape: (N, 1, H, W)
        smooth: Smoothing factor
        threshold: Threshold for binarizing predictions
    
    Returns:
        dice: Dice coefficient (0 to 1)
    """
    # Binarize predictions
    pred = (pred > threshold).float()
    
    # Flatten
    pred = pred.view(-1)
    target = target.view(-1)
    
    # Calculate intersection and union
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    
    # Calculate Dice
    dice = (2.0 * intersection + smooth) / (union + smooth)
    
    return dice.item()


def iou_score(pred, target, smooth=1.0, threshold=0.5):
    """
    Calculate IoU (Intersection over Union) / Jaccard Index.
    
    IoU = |A ∩ B| / |A ∪ B|
    
    Args:
        pred: Predicted mask (probabilities), shape: (N, 1, H, W)
        target: Ground truth mask, shape: (N, 1, H, W)
        smooth: Smoothing factor
        threshold: Threshold for binarizing predictions
    
    Returns:
        iou: IoU score (0 to 1)
    """
    # Binarize predictions
    pred = (pred > threshold).float()
    
    # Flatten
    pred = pred.view(-1)
    target = target.view(-1)
    
    # Calculate intersection and union
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    
    # Calculate IoU
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.item()


def pixel_accuracy(pred, target, threshold=0.5):
    """
    Calculate pixel-wise accuracy.
    
    Accuracy = Correct Pixels / Total Pixels
    
    Args:
        pred: Predicted mask (probabilities), shape: (N, 1, H, W)
        target: Ground truth mask, shape: (N, 1, H, W)
        threshold: Threshold for binarizing predictions
    
    Returns:
        accuracy: Pixel accuracy (0 to 1)
    """
    # Binarize predictions
    pred = (pred > threshold).float()
    
    # Calculate accuracy
    correct = (pred == target).sum()
    total = target.numel()
    
    return (correct / total).item()


def precision(pred, target, smooth=1.0, threshold=0.5):
    """
    Calculate Precision (Positive Predictive Value).
    
    Precision = TP / (TP + FP)
    
    Args:
        pred: Predicted mask, shape: (N, 1, H, W)
        target: Ground truth mask, shape: (N, 1, H, W)
        smooth: Smoothing factor
        threshold: Threshold for binarizing predictions
    
    Returns:
        precision: Precision score (0 to 1)
    """
    pred = (pred > threshold).float()
    
    pred = pred.view(-1)
    target = target.view(-1)
    
    true_positives = (pred * target).sum()
    predicted_positives = pred.sum()
    
    precision = (true_positives + smooth) / (predicted_positives + smooth)
    
    return precision.item()


def recall(pred, target, smooth=1.0, threshold=0.5):
    """
    Calculate Recall (Sensitivity / True Positive Rate).
    
    Recall = TP / (TP + FN)
    
    Args:
        pred: Predicted mask, shape: (N, 1, H, W)
        target: Ground truth mask, shape: (N, 1, H, W)
        smooth: Smoothing factor
        threshold: Threshold for binarizing predictions
    
    Returns:
        recall: Recall score (0 to 1)
    """
    pred = (pred > threshold).float()
    
    pred = pred.view(-1)
    target = target.view(-1)
    
    true_positives = (pred * target).sum()
    actual_positives = target.sum()
    
    recall = (true_positives + smooth) / (actual_positives + smooth)
    
    return recall.item()


def evaluate_batch(pred, target, threshold=0.5):
    """
    Evaluate all metrics for a batch.
    
    Args:
        pred: Predicted mask, shape: (N, 1, H, W)
        target: Ground truth mask, shape: (N, 1, H, W)
        threshold: Threshold for binarizing predictions
    
    Returns:
        dict: Dictionary of metric values
    """
    return {
        'dice': dice_coefficient(pred, target, threshold=threshold),
        'iou': iou_score(pred, target, threshold=threshold),
        'accuracy': pixel_accuracy(pred, target, threshold=threshold),
        'precision': precision(pred, target, threshold=threshold),
        'recall': recall(pred, target, threshold=threshold)
    }


if __name__ == "__main__":
    # Test metrics
    print("Testing metrics...")
    
    # Create dummy predictions and targets
    pred = torch.sigmoid(torch.randn(2, 1, 240, 240))
    target = (torch.rand(2, 1, 240, 240) > 0.5).float()
    
    metrics = evaluate_batch(pred, target)
    
    print("\nMetrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
