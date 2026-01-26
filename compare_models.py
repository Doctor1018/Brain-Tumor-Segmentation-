"""
Compare two model checkpoints to see which one is better
"""

import torch
import os

# Paths to models
best_model_path = "outputs/models/best_model.pth"
final_model_path = "outputs/models/final_model.pth"

def load_checkpoint_info(path):
    """Load checkpoint and extract metrics"""
    if not os.path.exists(path):
        return None
    
    checkpoint = torch.load(path, map_location='cpu')
    
    info = {
        'best_val_dice': checkpoint.get('best_val_dice', 0),
        'best_epoch': checkpoint.get('best_epoch', 0),
        'train_losses': checkpoint.get('train_losses', []),
        'val_losses': checkpoint.get('val_losses', []),
        'train_dices': checkpoint.get('train_dices', []),
        'val_dices': checkpoint.get('val_dices', []),
    }
    
    return info

print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

# Load best model
print("\n📊 BEST MODEL:")
best_info = load_checkpoint_info(best_model_path)
if best_info:
    print(f"  ✓ Best Validation Dice: {best_info['best_val_dice']:.4f}")
    print(f"  ✓ Best Epoch: {best_info['best_epoch']}")
    print(f"  ✓ Total Epochs Trained: {len(best_info['val_dices'])}")
    if best_info['val_dices']:
        print(f"  ✓ Final Val Dice: {best_info['val_dices'][-1]:.4f}")
else:
    print("  ✗ Not found")

# Load final model
print("\n📊 FINAL MODEL:")
final_info = load_checkpoint_info(final_model_path)
if final_info:
    print(f"  ✓ Best Validation Dice: {final_info['best_val_dice']:.4f}")
    print(f"  ✓ Best Epoch: {final_info['best_epoch']}")
    print(f"  ✓ Total Epochs Trained: {len(final_info['val_dices'])}")
    if final_info['val_dices']:
        print(f"  ✓ Final Val Dice: {final_info['val_dices'][-1]:.4f}")
else:
    print("  ✗ Not found")

# Comparison
print("\n" + "=" * 60)
print("VERDICT:")
print("=" * 60)

if best_info and final_info:
    if best_info['best_val_dice'] > final_info['best_val_dice']:
        print(f"🏆 BEST_MODEL.PTH is superior!")
        print(f"   Dice: {best_info['best_val_dice']:.4f} vs {final_info['best_val_dice']:.4f}")
        print(f"   Difference: +{(best_info['best_val_dice'] - final_info['best_val_dice']):.4f}")
    elif final_info['best_val_dice'] > best_info['best_val_dice']:
        print(f"🏆 FINAL_MODEL.PTH is superior!")
        print(f"   Dice: {final_info['best_val_dice']:.4f} vs {best_info['best_val_dice']:.4f}")
        print(f"   Difference: +{(final_info['best_val_dice'] - best_info['best_val_dice']):.4f}")
    else:
        print("⚖️  Both models have the same performance")
        print(f"   Dice: {best_info['best_val_dice']:.4f}")
elif best_info:
    print("🏆 Only BEST_MODEL.PTH exists")
elif final_info:
    print("🏆 Only FINAL_MODEL.PTH exists")
else:
    print("❌ No models found!")

print("=" * 60)
