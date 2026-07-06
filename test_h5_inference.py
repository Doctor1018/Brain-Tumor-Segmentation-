import os
import h5py
import numpy as np
import torch
import csv
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from src.inference import TumorSegmentationInference

def main():
    model_path = "outputs/models/best_model.pth"
    data_dir = r"c:\Users\91920\Desktop\resume\brain\BraTS2020_training_data\content\data"
    csv_path = r"c:\Users\91920\Desktop\resume\brain\BraTS20 Training Metadata.csv"
    
    predictor = TumorSegmentationInference(model_path)
    
    tumor_files = []
    healthy_files = []
    
    # Read CSV
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = os.path.basename(row['slice_path'])
            file_path = os.path.join(data_dir, filename)
            
            # Skip if file does not exist locally
            if not os.path.exists(file_path):
                continue
                
            target = int(row['target'])
            l0 = int(row['label0_pxl_cnt'])
            l1 = int(row['label1_pxl_cnt'])
            l2 = int(row['label2_pxl_cnt'])
            total_tumor_pixels = l0 + l1 + l2
            
            if target == 1 and total_tumor_pixels > 500 and len(tumor_files) < 3:
                tumor_files.append((filename, file_path, total_tumor_pixels))
            elif target == 0 and len(healthy_files) < 3:
                # Make sure there is brain tissue (e.g. not just background slice)
                # Slices near the middle are better (slice index 50 to 100)
                slice_idx = int(row['slice'])
                if 50 <= slice_idx <= 100:
                    healthy_files.append((filename, file_path))
                    
            if len(tumor_files) >= 3 and len(healthy_files) >= 3:
                break
                
    print("\n--- Testing on ACTUAL 4-channel H5 files ---")
    for name, path, pixels in tumor_files:
        with h5py.File(path, 'r') as f:
            image = np.array(f['image']).astype(np.float32)
        if image.max() > 0:
            image = image / image.max()
        input_tensor = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).to(predictor.device)
        with torch.no_grad():
            output = predictor.model(input_tensor)
        pred_mask = (output > 0.5).float().squeeze().cpu().numpy()
        pred_pixels = np.sum(pred_mask)
        print(f"Tumor File: {name} | GT Tumor Pixels: {pixels} | Pred Tumor Pixels: {int(pred_pixels)}")
        
    for name, path in healthy_files:
        with h5py.File(path, 'r') as f:
            image = np.array(f['image']).astype(np.float32)
        if image.max() > 0:
            image = image / image.max()
        input_tensor = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).to(predictor.device)
        with torch.no_grad():
            output = predictor.model(input_tensor)
        pred_mask = (output > 0.5).float().squeeze().cpu().numpy()
        pred_pixels = np.sum(pred_mask)
        print(f"Healthy File: {name} | GT Tumor Pixels: 0 | Pred Tumor Pixels: {int(pred_pixels)}")
        
    print("\n--- Testing on REPEATED SINGLE-CHANNEL (FLAIR) ---")
    for name, path, pixels in tumor_files:
        with h5py.File(path, 'r') as f:
            image = np.array(f['image']).astype(np.float32)
        flair = image[:, :, 3]
        if flair.max() > 0:
            flair = flair / flair.max()
        flair_4ch = np.stack([flair, flair*0.9, flair*1.1, np.clip(flair*1.05, 0, 1)], axis=0)
        input_tensor = torch.from_numpy(flair_4ch).unsqueeze(0).to(predictor.device)
        with torch.no_grad():
            output = predictor.model(input_tensor)
        pred_mask = (output > 0.5).float().squeeze().cpu().numpy()
        pred_pixels = np.sum(pred_mask)
        print(f"FLAIR-only Tumor File: {name} | GT Pixels: {pixels} | Pred Pixels: {int(pred_pixels)}")
        
    for name, path in healthy_files:
        with h5py.File(path, 'r') as f:
            image = np.array(f['image']).astype(np.float32)
        flair = image[:, :, 3]
        if flair.max() > 0:
            flair = flair / flair.max()
        flair_4ch = np.stack([flair, flair*0.9, flair*1.1, np.clip(flair*1.05, 0, 1)], axis=0)
        input_tensor = torch.from_numpy(flair_4ch).unsqueeze(0).to(predictor.device)
        with torch.no_grad():
            output = predictor.model(input_tensor)
        pred_mask = (output > 0.5).float().squeeze().cpu().numpy()
        pred_pixels = np.sum(pred_mask)
        print(f"FLAIR-only Healthy File: {name} | GT Pixels: 0 | Pred Pixels: {int(pred_pixels)}")

if __name__ == '__main__':
    main()
