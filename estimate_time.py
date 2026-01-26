"""
Estimate training time for 5 epochs
"""

import torch
import time
from src import config
from src.dataset import get_data_loaders

print("=" * 60)
print("TRAINING TIME ESTIMATION")
print("=" * 60)

# Check GPU availability
device = config.DEVICE
print(f"\nDevice: {device}")

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")

# Load data to measure iteration time
print("\nLoading data...")
train_loader, val_loader, test_loader = get_data_loaders(batch_size=config.BATCH_SIZE, num_workers=4)

train_batches = len(train_loader)
val_batches = len(val_loader)

print(f"\nDataset Info:")
print(f"  Training batches: {train_batches}")
print(f"  Validation batches: {val_batches}")
print(f"  Batch size: {config.BATCH_SIZE}")

# Create dummy model for time estimation
from src.model import UNet
model = UNet(n_channels=config.IN_CHANNELS, n_classes=config.OUT_CHANNELS)
model.to(device)
model.train()

# Time a few training iterations
print("\nMeasuring training speed...")
criterion = torch.nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

times = []
for i, (images, masks) in enumerate(train_loader):
    if i >= 10:  # Measure 10 batches
        break
    
    images = images.to(device)
    masks = masks.to(device)
    
    start = time.time()
    
    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, masks)
    loss.backward()
    optimizer.step()
    
    elapsed = time.time() - start
    times.append(elapsed)

avg_time_per_batch = sum(times) / len(times)

# Estimate total time
train_time_per_epoch = avg_time_per_batch * train_batches
val_time_per_epoch = avg_time_per_batch * 0.5 * val_batches  # Validation is faster (no backprop)
total_time_per_epoch = train_time_per_epoch + val_time_per_epoch

total_time_5_epochs = total_time_per_epoch * 5

print("\n" + "=" * 60)
print("TIME ESTIMATES")
print("=" * 60)
print(f"\nPer Batch: {avg_time_per_batch:.2f} seconds")
print(f"Per Epoch: {total_time_per_epoch/60:.1f} minutes ({total_time_per_epoch:.0f} seconds)")
print(f"\n5 Epochs: {total_time_5_epochs/60:.1f} minutes ({total_time_5_epochs/3600:.2f} hours)")

print("\n" + "=" * 60)
print(f"🚀 Starting training in 5 seconds...")
print("=" * 60)

time.sleep(5)
