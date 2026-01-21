"""
Loss functions for Brain Tumor Segmentation

Combines Dice Loss and Binary Cross-Entropy for handling class imbalance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    Dice Loss = 1 - Dice
    
    Args:
        smooth: Smoothing factor to avoid division by zero
    """
    
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted mask (after sigmoid), shape: (N, 1, H, W)
            target: Ground truth mask, shape: (N, 1, H, W)
        """
        # Flatten predictions and targets
        pred = pred.view(-1)
        target = target.view(-1)
        
        # Calculate intersection and union
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()
        
        # Calculate Dice coefficient
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return 1 - dice


class BCEDiceLoss(nn.Module):
    """
    Combined Binary Cross-Entropy and Dice Loss.
    
    This combination is effective for segmentation tasks with class imbalance:
    - BCE encourages pixel-wise accuracy
    - Dice focuses on overlap between prediction and ground truth
    
    Args:
        bce_weight: Weight for BCE loss
        dice_weight: Weight for Dice loss
    """
    
    def __init__(self, bce_weight=None, dice_weight=None):
        super().__init__()
        
        if bce_weight is None:
            bce_weight = config.BCE_WEIGHT
        if dice_weight is None:
            dice_weight = config.DICE_WEIGHT
        
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted mask (after sigmoid), shape: (N, 1, H, W)
            target: Ground truth mask, shape: (N, 1, H, W)
        """
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL(p) = -alpha * (1 - p)^gamma * log(p)
    
    Args:
        alpha: Weighting factor for positive class
        gamma: Focusing parameter (reduces loss for easy examples)
    """
    
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted mask (after sigmoid), shape: (N, 1, H, W)
            target: Ground truth mask, shape: (N, 1, H, W)
        """
        # Flatten
        pred = pred.view(-1)
        target = target.view(-1)
        
        # Calculate focal loss
        bce = F.binary_cross_entropy(pred, target, reduction='none')
        
        # pt = p if y=1 else 1-p
        pt = torch.where(target == 1, pred, 1 - pred)
        
        # Focal weight
        focal_weight = (1 - pt) ** self.gamma
        
        # Alpha weighting
        alpha_weight = torch.where(target == 1, self.alpha, 1 - self.alpha)
        
        focal_loss = alpha_weight * focal_weight * bce
        
        return focal_loss.mean()


if __name__ == "__main__":
    # Test loss functions
    print("Testing loss functions...")
    
    # Create dummy predictions and targets
    pred = torch.sigmoid(torch.randn(2, 1, 240, 240))
    target = (torch.rand(2, 1, 240, 240) > 0.5).float()
    
    # Test Dice Loss
    dice_loss = DiceLoss()
    print(f"Dice Loss: {dice_loss(pred, target):.4f}")
    
    # Test BCE + Dice Loss
    bce_dice_loss = BCEDiceLoss()
    print(f"BCE + Dice Loss: {bce_dice_loss(pred, target):.4f}")
    
    # Test Focal Loss
    focal_loss = FocalLoss()
    print(f"Focal Loss: {focal_loss(pred, target):.4f}")
