"""
Auto Training Script
Waits for current training to finish, then continues with more epochs.
"""

import subprocess
import sys
import os
import time

# Configuration
EPOCHS_TO_RUN = 10
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SRC_DIR, "config.py")

def update_epochs(new_epochs):
    """Update NUM_EPOCHS in config.py"""
    with open(CONFIG_PATH, 'r') as f:
        content = f.read()
    
    # Find and replace NUM_EPOCHS line
    lines = content.split('\n')
    for i, line in enumerate(lines):
        if line.strip().startswith('NUM_EPOCHS'):
            lines[i] = f'NUM_EPOCHS = {new_epochs}'
            break
    
    with open(CONFIG_PATH, 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"Updated config.py: NUM_EPOCHS = {new_epochs}")

def wait_for_training_to_finish():
    """Wait for any existing training process to finish"""
    print("Waiting for current training to complete...")
    print("Checking every 30 seconds for running train.py processes...\n")
    
    while True:
        # Check if train.py is running (Windows)
        result = subprocess.run(
            ['tasklist', '/FI', 'IMAGENAME eq python.exe', '/FO', 'CSV'],
            capture_output=True, text=True
        )
        
        # Count python processes - a rough check
        # When we're the only python process, training is done
        python_count = result.stdout.count('python.exe')
        
        if python_count <= 1:  # Only this script is running
            print("No other training detected. Proceeding...")
            break
        
        print(f"Training still running ({python_count-1} python process(es)). Waiting 30s...")
        time.sleep(30)

def run_training():
    """Run the training script"""
    print(f"\n{'='*50}")
    print(f"Starting training for {EPOCHS_TO_RUN} epochs...")
    print(f"{'='*50}\n")
    
    subprocess.run([sys.executable, "train.py"], cwd=SRC_DIR)

if __name__ == "__main__":
    print("="*50)
    print("AUTO TRAINING CONTINUATION SCRIPT")
    print("="*50)
    print(f"Will run {EPOCHS_TO_RUN} epochs after current training finishes\n")
    
    # Wait for current training to finish
    wait_for_training_to_finish()
    
    # Give a small buffer
    time.sleep(5)
    
    # Update config
    update_epochs(EPOCHS_TO_RUN)
    
    # Run training
    run_training()
    
    print("\n" + "="*50)
    print("AUTO TRAINING COMPLETE!")
    print("="*50)
