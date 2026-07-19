import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset configuration
RAW_DATA_DIR = os.path.join(BASE_DIR, "Dataset_raw")
SPLIT_DATA_DIR = os.path.join(BASE_DIR, "dataset")

# Train / Validation / Test split ratios (must sum to 1.0)
SPLIT_RATIOS = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1
}

# Image parameters
IMAGE_SIZE = (224, 224)

# Training hyperparameters
BATCH_SIZE = 16
LEARNING_RATE = 0.001
EPOCHS = 10
NUM_WORKERS = 0  # 0 is safest for Windows compatibility

# Model save paths
MODEL_DIR = os.path.join(BASE_DIR, "models")
WEIGHTS_DIR = os.path.join(MODEL_DIR, "weights")
BEST_MODEL_PATH = os.path.join(WEIGHTS_DIR, "best_model.pt")
LAST_MODEL_PATH = os.path.join(WEIGHTS_DIR, "last_model.pt")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.txt")

# Output folders
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DETECTED_IMAGES_DIR = os.path.join(OUTPUT_DIR, "detected_images")
DETECTED_VIDEOS_DIR = os.path.join(OUTPUT_DIR, "detected_videos")
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")

# Helper to ensure all required directories exist
def create_required_directories():
    directories = [
        SPLIT_DATA_DIR,
        os.path.join(SPLIT_DATA_DIR, "train"),
        os.path.join(SPLIT_DATA_DIR, "validation"),
        os.path.join(SPLIT_DATA_DIR, "test"),
        MODEL_DIR,
        WEIGHTS_DIR,
        OUTPUT_DIR,
        DETECTED_IMAGES_DIR,
        DETECTED_VIDEOS_DIR,
        REPORTS_DIR,
        LOGS_DIR
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

# Helper to load class labels
def load_class_labels():
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, "r") as f:
            return [line.strip() for line in f.readlines() if line.strip()]
    elif os.path.exists(RAW_DATA_DIR):
        # Dynamically list directories under raw Dataset
        classes = sorted([d for d in os.listdir(RAW_DATA_DIR) if os.path.isdir(os.path.join(RAW_DATA_DIR, d))])
        return classes
    return ["drinking", "eating", "fighting", "running", "sitting", "sleeping", "texting", "using_laptop"]
