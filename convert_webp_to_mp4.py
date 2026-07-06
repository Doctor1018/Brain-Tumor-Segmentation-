import os
import cv2
import numpy as np
from PIL import Image

def main():
    webp_path = r"C:\Users\91920\.gemini\antigravity-ide\brain\82d9762c-dc21-4bf4-a128-a14c156e92aa\dashboard_full_demo_1783329811101.webp"
    mp4_path = r"c:\Users\91920\Desktop\resume\brain\Brain-Tumor-Segmentation-\dashboard_demo.mp4"
    
    if not os.path.exists(webp_path):
        print(f"Error: WebP file not found at {webp_path}")
        return
        
    print(f"Opening WebP animation: {webp_path}")
    img = Image.open(webp_path)
    
    # Get frame size and count
    width, height = img.size
    print(f"Frame size: {width}x{height}")
    
    # Try to find frame rate
    duration = img.info.get('duration', 100) # duration per frame in milliseconds
    fps = max(1, int(1000 / duration)) if duration > 0 else 10
    print(f"Detected frame duration: {duration} ms (~{fps} FPS)")
    
    # Initialize OpenCV VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(mp4_path, fourcc, fps, (width, height))
    
    if not writer.isOpened():
        print("Error: Could not open VideoWriter. Trying alternative codec 'avc1'...")
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        writer = cv2.VideoWriter(mp4_path, fourcc, fps, (width, height))
        
    if not writer.isOpened():
        print("Error: Could not open VideoWriter with alternative codec.")
        return
        
    frame_idx = 0
    try:
        while True:
            # Copy frame to avoid modify-in-place issues
            frame = img.convert('RGB')
            # Convert PIL RGB to OpenCV BGR
            frame_np = np.array(frame)
            frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
            
            # Write frame
            writer.write(frame_bgr)
            frame_idx += 1
            
            # Advance frame
            img.seek(img.tell() + 1)
    except EOFError:
        pass
        
    writer.release()
    print(f"Successfully converted WebP to MP4!")
    print(f"Saved to: {mp4_path}")
    print(f"Total frames written: {frame_idx}")

if __name__ == '__main__':
    main()
