import os
import shutil

# Paths
base_dir = r"d:\Human_Vulnerable_Action_Detection"
raw_old = os.path.join(base_dir, "Dataset")
raw_new = os.path.join(base_dir, "Dataset_raw")
labels_file = os.path.join(base_dir, "models", "labels.txt")

def clean_and_rename():
    print("Starting cleanup process...")
    
    # 1. Rename Dataset to Dataset_raw if it exists
    if os.path.exists(raw_old) and not os.path.exists(raw_new):
        print(f"Renaming {raw_old} -> {raw_new}")
        os.rename(raw_old, raw_new)
    elif os.path.exists(raw_old) and os.path.exists(raw_new):
        print("Both directories exist. Merging files and cleaning up...")
        # If both exist, move files from old to new and delete old
        for item in os.listdir(raw_old):
            src = os.path.join(raw_old, item)
            dst = os.path.join(raw_new, item)
            if os.path.isdir(src):
                if item not in ["train", "validation", "test"]:
                    shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
        shutil.rmtree(raw_old)
        
    target_raw = raw_new if os.path.exists(raw_new) else raw_old
    print(f"Target raw dataset directory: {target_raw}")
    
    # 2. Delete nested train, validation, test folders inside the raw dataset
    for folder in ["train", "validation", "test"]:
        folder_path = os.path.join(target_raw, folder)
        if os.path.exists(folder_path):
            print(f"Removing nested split folder: {folder_path}")
            shutil.rmtree(folder_path)
            
    # 3. Delete old split dataset directory to ensure clean start
    split_dir = os.path.join(base_dir, "dataset")
    if os.path.exists(split_dir):
        print(f"Removing old split dataset directory: {split_dir}")
        shutil.rmtree(split_dir)
        
    # 4. Remove corrupted labels.txt
    if os.path.exists(labels_file):
        print(f"Removing corrupted labels file: {labels_file}")
        os.remove(labels_file)
        
    print("Cleanup completed successfully!")

if __name__ == "__main__":
    clean_and_rename()
