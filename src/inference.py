"""
Inference script for Brain Tumor Segmentation
Loads trained model and makes predictions on new images
"""

import os
import torch
import numpy as np
import cv2
from PIL import Image

from src import config
from src.model import UNet


class TumorSegmentationInference:
    """Inference class for brain tumor segmentation"""
    
    def __init__(self, model_path, device=None):
        """
        Initialize inference model
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to run inference on
        """
        self.device = device or config.DEVICE
        self.model = UNet(n_channels=config.IN_CHANNELS, n_classes=config.OUT_CHANNELS)
        
        # Load model weights
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
            
            # Store model metadata
            self.best_dice = checkpoint.get('best_val_dice', 0)
            self.best_epoch = checkpoint.get('best_epoch', 0)
            
            print(f"✓ Model loaded from {model_path}")
            print(f"  Best Dice: {self.best_dice:.4f} (Epoch {self.best_epoch})")
        else:
            raise FileNotFoundError(f"Model not found at {model_path}")
    
    def preprocess_image(self, image_path_or_array, target_size=240):
        """
        Preprocess image for model input
        
        Args:
            image_path_or_array: Path to image or numpy array
            target_size: Target size for resizing
            
        Returns:
            Preprocessed tensor ready for model
        """
        # Load image
        if isinstance(image_path_or_array, str):
            image = cv2.imread(image_path_or_array, cv2.IMREAD_GRAYSCALE)
            if image is None:
                # Try with PIL
                image = Image.open(image_path_or_array).convert('L')
                image = np.array(image)
        else:
            image = image_path_or_array
            
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            # Gradio sends RGB images, OpenCV expects BGR
            if image.shape[2] == 3:
                # Convert RGB to grayscale
                image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            elif image.shape[2] == 4:
                # RGBA to grayscale
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        
        # Resize to target size
        if image.shape[:2] != (target_size, target_size):
            image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        
        # Normalize to [0, 1]
        image = image.astype(np.float32)
        if image.max() > 0:
            image = image / image.max()
        
        # Stack to 4 channels (simulating multi-modal MRI)
        # In a real scenario, you'd have 4 different modalities
        # Here we create variations for better representation
        image_4ch = np.stack([
            image,  # Original
            image * 0.9,  # Slight variation 1
            image * 1.1,  # Slight variation 2
            np.clip(image * 1.05, 0, 1)  # Slight variation 3
        ], axis=0)
        
        # Convert to tensor and add batch dimension
        tensor = torch.from_numpy(image_4ch).unsqueeze(0)  # (1, 4, H, W)
        
        return tensor
    
    @torch.no_grad()
    def predict(self, image_path_or_array):
        """
        Make prediction on a single image
        
        Args:
            image_path_or_array: Path to image or numpy array
            
        Returns:
            dict with 'mask' (binary mask), 'confidence', and 'probability_map' (raw sigmoid output)
        """
        # Preprocess
        input_tensor = self.preprocess_image(image_path_or_array)
        input_tensor = input_tensor.to(self.device)
        
        # Predict
        output = self.model(input_tensor)  # Output shape: (1, 1, H, W)
        
        # Convert to binary mask (threshold at 0.5)
        pred_mask = (output > 0.5).float()
        
        # Calculate confidence (average prediction value)
        confidence = output.mean().item()
        
        # Get probability map (raw sigmoid output 0→1)
        prob_map = output.squeeze().cpu().numpy()  # (H, W) with values 0-1
        
        # Convert to numpy
        mask = pred_mask.squeeze().cpu().numpy()  # (H, W)
        
        return {
            'mask': mask,
            'confidence': confidence,
            'raw_output': output.squeeze().cpu().numpy(),
            'probability_map': prob_map  # NEW: Raw probabilities
        }
    
    def visualize_prediction(self, original_image, prediction_result):
        """
        Create visualization with tumor overlay
        
        Args:
            original_image: Original input image (path or numpy array)
            prediction_result: Result from predict()
            
        Returns:
            RGB image with tumor highlighted
        """
        # Load original image
        if isinstance(original_image, str):
            img = cv2.imread(original_image, cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.array(Image.open(original_image).convert('L'))
        else:
            img = original_image
        
        # Convert to grayscale if needed
        if len(img.shape) == 3:
            if img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
            
        # Resize to 240x240 to match mask
        if img.shape[:2] != (240, 240):
            img = cv2.resize(img, (240, 240))
        
        # Convert to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        
        # Create colored overlay (red for tumor)
        mask = prediction_result['mask']
        overlay = img_rgb.copy()
        overlay[mask > 0.5] = [255, 0, 0]  # Red for tumor
        
        # Blend
        alpha = 0.4
        visualized = cv2.addWeighted(img_rgb, 1 - alpha, overlay, alpha, 0)
        
        return visualized


if __name__ == "__main__":
    # Test inference
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python inference.py <model_path> <image_path>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    image_path = sys.argv[2]
    
    # Initialize
    predictor = TumorSegmentationInference(model_path)
    
    # Predict
    print(f"\nPredicting on: {image_path}")
    result = predictor.predict(image_path)
    
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Tumor detected: {'Yes' if result['mask'].sum() > 0 else 'No'}")
    
    # Visualize
    viz = predictor.visualize_prediction(image_path, result)
    
    # Save visualization
    output_path = "prediction_output.png"
    cv2.imwrite(output_path, cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))
    print(f"\n✓ Visualization saved to {output_path}")
