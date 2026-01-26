"""
Training script for Brain Tumor Segmentation Model
"""

import os
import sys
import time
import argparse
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.dataset import get_data_loaders
from src.model import UNet
from src.losses import BCEDiceLoss
from src.metrics import dice_coefficient, iou_score


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_score):
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0
        
        return self.early_stop


class Trainer:
    """
    Training manager for the segmentation model.
    
    Args:
        model: U-Net model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
    """
    
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, 
                 scheduler=None, device=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device or config.DEVICE
        
        self.model.to(self.device)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_dices = []
        self.val_dices = []
        
        # Best model tracking
        self.best_val_dice = 0
        self.best_epoch = 0
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        
        epoch_loss = 0
        epoch_dice = 0
        
        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Calculate metrics
            epoch_loss += loss.item()
            epoch_dice += dice_coefficient(outputs.detach(), masks)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        epoch_loss /= len(self.train_loader)
        epoch_dice /= len(self.train_loader)
        
        return epoch_loss, epoch_dice
    
    @torch.no_grad()
    def validate(self):
        """Validate the model."""
        self.model.eval()
        
        epoch_loss = 0
        epoch_dice = 0
        epoch_iou = 0
        
        for images, masks in tqdm(self.val_loader, desc="Validating", leave=False):
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            
            epoch_loss += loss.item()
            epoch_dice += dice_coefficient(outputs, masks)
            epoch_iou += iou_score(outputs, masks)
        
        epoch_loss /= len(self.val_loader)
        epoch_dice /= len(self.val_loader)
        epoch_iou /= len(self.val_loader)
        
        return epoch_loss, epoch_dice, epoch_iou
    
    def train(self, num_epochs, save_dir=None):
        """
        Full training loop.
        
        Args:
            num_epochs: Number of epochs to train
            save_dir: Directory to save model checkpoints
        """
        if save_dir is None:
            save_dir = config.MODEL_DIR
        
        os.makedirs(save_dir, exist_ok=True)
        
        early_stopping = EarlyStopping(
            patience=config.PATIENCE, 
            min_delta=config.MIN_DELTA
        )
        
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {self.model.count_parameters():,}")
        print("-" * 50)
        
        for epoch in range(1, num_epochs + 1):
            start_time = time.time()
            
            # Train
            train_loss, train_dice = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_dices.append(train_dice)
            
            # Validate
            val_loss, val_dice, val_iou = self.validate()
            self.val_losses.append(val_loss)
            self.val_dices.append(val_dice)
            
            # Learning rate scheduling
            if self.scheduler:
                if isinstance(self.scheduler, CosineAnnealingWarmRestarts):
                    self.scheduler.step()
                else:
                    self.scheduler.step(val_loss)
            
            epoch_time = time.time() - start_time
            
            # Print epoch summary
            print(f"Epoch {epoch}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train - Loss: {train_loss:.4f}, Dice: {train_dice:.4f}")
            print(f"  Valid - Loss: {val_loss:.4f}, Dice: {val_dice:.4f}, IoU: {val_iou:.4f}")
            
            # Save best model
            if val_dice > self.best_val_dice:
                self.best_val_dice = val_dice
                self.best_epoch = epoch
                self.save_checkpoint(os.path.join(save_dir, "best_model.pth"))
                print(f"  ✓ New best model saved (Dice: {val_dice:.4f})")
            
            # Early stopping
            if early_stopping(val_dice):
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break
            
            print()
        
        print("-" * 50)
        print(f"Training complete! Best Dice: {self.best_val_dice:.4f} (Epoch {self.best_epoch})")
        
        # Save final model
        self.save_checkpoint(os.path.join(save_dir, "final_model.pth"))
        
        # Plot training curves
        self.plot_training_curves(save_dir)
        
        return self.best_val_dice
    
    def save_checkpoint(self, path):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_dices': self.train_dices,
            'val_dices': self.val_dices,
            'best_val_dice': self.best_val_dice,
            'best_epoch': self.best_epoch
        }, path)
    
    def load_checkpoint(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.train_dices = checkpoint.get('train_dices', [])
        self.val_dices = checkpoint.get('val_dices', [])
        self.best_val_dice = checkpoint.get('best_val_dice', 0)
        self.best_epoch = checkpoint.get('best_epoch', 0)
    
    def plot_training_curves(self, save_dir):
        """Plot and save training curves."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss curve
        axes[0].plot(self.train_losses, label='Train Loss')
        axes[0].plot(self.val_losses, label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Dice curve
        axes[1].plot(self.train_dices, label='Train Dice')
        axes[1].plot(self.val_dices, label='Val Dice')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Dice Coefficient')
        axes[1].set_title('Training and Validation Dice')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150)
        plt.close()
        print(f"Training curves saved to {save_dir}/training_curves.png")


def main(args):
    """Main training function."""
    
    # Set random seed for reproducibility
    torch.manual_seed(config.RANDOM_SEED)
    
    # Create data loaders
    print("Loading data...")
    train_loader, val_loader, test_loader = get_data_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Create model
    print("Creating model...")
    model = UNet(n_channels=config.IN_CHANNELS, n_classes=config.OUT_CHANNELS)
    
    # Loss function
    criterion = BCEDiceLoss()
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler - CosineAnnealing with warm restarts
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,        # Restart every 10 epochs
        T_mult=2,      # Double the restart period each time
        eta_min=1e-6   # Minimum learning rate
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=config.DEVICE
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        if os.path.exists(args.resume):
            print(f"\n✓ Resuming from checkpoint: {args.resume}")
            trainer.load_checkpoint(args.resume)
            print(f"  Previous best Dice: {trainer.best_val_dice:.4f} (Epoch {trainer.best_epoch})")
        else:
            print(f"\n⚠️  Warning: Checkpoint not found at {args.resume}")
            print("   Starting training from scratch...")
    
    # Train
    trainer.train(num_epochs=args.epochs)
    
    return trainer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Brain Tumor Segmentation Model")
    parser.add_argument('--epochs', type=int, default=config.NUM_EPOCHS,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=config.LEARNING_RATE,
                        help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    main(args)
