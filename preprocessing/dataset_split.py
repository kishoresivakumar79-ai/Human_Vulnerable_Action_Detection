import os
import sys
# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shutil
import random
from config import RAW_DATA_DIR, SPLIT_DATA_DIR, SPLIT_RATIOS, LABELS_PATH, create_required_directories

def split_dataset(seed=42):
    # Set seed for reproducibility
    random.seed(seed)
    
    # Ensure raw data folder exists
    if not os.path.exists(RAW_DATA_DIR):
        print(f"Error: Raw dataset folder {RAW_DATA_DIR} does not exist.")
        return False
        
    # Get all action classes
    classes = sorted([d for d in os.listdir(RAW_DATA_DIR) if os.path.isdir(os.path.join(RAW_DATA_DIR, d))])
    if not classes:
        print(f"Error: No subdirectories found in {RAW_DATA_DIR}.")
        return False
        
    print(f"Found {len(classes)} classes: {classes}")
    
    # Ensure split target directories and output directories exist
    create_required_directories()
    
    # Write the classes to labels.txt
    with open(LABELS_PATH, "w") as f:
        for c in classes:
            f.write(c + "\n")
    print(f"Class labels written to {LABELS_PATH}")
    
    # Define sub-splits and translate 'val' key to validation directory name
    split_folders = {
        "train": "train",
        "val": "validation",
        "test": "test"
    }
    
    for class_name in classes:
        class_raw_dir = os.path.join(RAW_DATA_DIR, class_name)
        
        # Get all valid image files
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = [f for f in os.listdir(class_raw_dir) if os.path.splitext(f.lower())[1] in valid_extensions]
        
        if not files:
            print(f"Warning: No images found for class '{class_name}'. skipping.")
            continue
            
        random.shuffle(files)
        
        # Calculate split indices
        total_files = len(files)
        train_count = int(total_files * SPLIT_RATIOS["train"])
        val_count = int(total_files * SPLIT_RATIOS["val"])
        
        train_files = files[:train_count]
        val_files = files[train_count:train_count + val_count]
        test_files = files[train_count + val_count:]
        
        splits = {
            "train": train_files,
            "val": val_files,
            "test": test_files
        }
        
        print(f"Class '{class_name}': {total_files} images -> Split: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")
        
        # Copy files to respective split directories
        for split_key, split_file_list in splits.items():
            split_dir_name = split_folders[split_key]
            dest_dir = os.path.join(SPLIT_DATA_DIR, split_dir_name, class_name)
            os.makedirs(dest_dir, exist_ok=True)
            
            for file_name in split_file_list:
                src_path = os.path.join(class_raw_dir, file_name)
                dest_path = os.path.join(dest_dir, file_name)
                shutil.copy2(src_path, dest_path)
                
    print("Dataset splitting completed successfully.")
    return True

if __name__ == "__main__":
    split_dataset()
