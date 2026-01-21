"""
Configuration file for Brain Tumor Segmentation Model
Contains all hyperparameters, paths, and settings
"""

import os
import torch

# ==================== PATHS ====================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "BraTS2020_training_data", "content", "data")
METADATA_CSV = os.path.join(os.path.dirname(BASE_DIR), "BraTS20 Training Metadata.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
PRED_DIR = os.path.join(OUTPUT_DIR, "predictions")

# Create output directories if they don't exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

# ==================== DEBUG MODE ====================
DEBUG_MODE = False  # Set to False for full training
DEBUG_SAMPLES = 2000  # Number of samples for debug mode

# ==================== MODEL ====================
IMAGE_SIZE = 128 if DEBUG_MODE else 240  # Smaller for debug
IN_CHANNELS = 4   # Number of input channels (T1, T1ce, T2, FLAIR)
OUT_CHANNELS = 1  # Binary segmentation output

# ==================== TRAINING ====================
BATCH_SIZE = 8 if DEBUG_MODE else 16
LEARNING_RATE = 1e-4
NUM_EPOCHS = 3 if DEBUG_MODE else 10
WEIGHT_DECAY = 1e-5

# ==================== DATA SPLIT ====================
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
RANDOM_SEED = 42

# ==================== DEVICE ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== LOSS WEIGHTS ====================
DICE_WEIGHT = 0.5
BCE_WEIGHT = 0.5

# ==================== AUGMENTATION ====================
AUGMENT_TRAIN = True
FLIP_PROB = 0.5
ROTATE_PROB = 0.3
BRIGHTNESS_RANGE = (0.9, 1.1)

# ==================== EARLY STOPPING ====================
PATIENCE = 10
MIN_DELTA = 0.001

print(f"Configuration loaded. DEBUG_MODE={DEBUG_MODE}, Image size={IMAGE_SIZE}, Device={DEVICE}")
