import os
import h5py
import numpy as np
import cv2

def main():
    data_dir = r"c:\Users\91920\Desktop\resume\brain\BraTS2020_training_data\content\data"
    output_dir = r"c:\Users\91920\Desktop\resume\brain\Brain-Tumor-Segmentation-\sample_scans"
    os.makedirs(output_dir, exist_ok=True)
    
    files = [f for f in os.listdir(data_dir) if f.endswith('.h5')]
    print(f"Found {len(files)} h5 files.")
    
    tumor_count = 0
    healthy_count = 0
    
    for filename in files:
        file_path = os.path.join(data_dir, filename)
        try:
            with h5py.File(file_path, 'r') as f:
                image = np.array(f['image'])
                mask = np.array(f['mask'])
                
            # Combine mask channels
            if len(mask.shape) == 3:
                binary_mask = (mask.sum(axis=-1) > 0).astype(np.uint8)
            else:
                binary_mask = (mask > 0).astype(np.uint8)
                
            has_tumor = np.sum(binary_mask) > 100 # require at least 100 pixels of tumor
            
            # Save FLAIR modality (channel 3) or T2 (channel 2)
            # Modalities: 0: T1, 1: T1ce, 2: T2, 3: FLAIR
            mri_slice = image[:, :, 3] # FLAIR is usually best for showing tumors
            
            # Normalize to 0-255
            if mri_slice.max() > 0:
                mri_slice = (mri_slice / mri_slice.max() * 255).astype(np.uint8)
            else:
                mri_slice = mri_slice.astype(np.uint8)
                
            # Save based on classification
            if has_tumor and tumor_count < 3:
                out_name = f"tumor_sample_{tumor_count + 1}.png"
                cv2.imwrite(os.path.join(output_dir, out_name), mri_slice)
                print(f"Saved {out_name} with tumor pixels: {np.sum(binary_mask)}")
                tumor_count += 1
            elif not has_tumor and healthy_count < 2:
                # Make sure the slice actually has some brain content (not just empty black background)
                if np.mean(mri_slice) > 10:
                    out_name = f"healthy_sample_{healthy_count + 1}.png"
                    cv2.imwrite(os.path.join(output_dir, out_name), mri_slice)
                    print(f"Saved {out_name} (healthy)")
                    healthy_count += 1
                    
            if tumor_count >= 3 and healthy_count >= 2:
                break
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            
    print("Done extracting sample scans!")

if __name__ == '__main__':
    main()
