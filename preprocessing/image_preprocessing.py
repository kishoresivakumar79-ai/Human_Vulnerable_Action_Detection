import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from preprocessing.augmentation import get_val_transforms

def preprocess_image_path(image_path):
    """
    Load image from path and apply preprocessing transforms for inference.
    Returns a PyTorch tensor with shape (1, 3, H, W).
    """
    try:
        img = Image.open(image_path).convert("RGB")
        val_transforms = get_val_transforms()
        tensor = val_transforms(img)
        # Add batch dimension: (1, 3, H, W)
        return tensor.unsqueeze(0)
    except Exception as e:
        print(f"Error preprocessing image {image_path}: {e}")
        return None

def preprocess_numpy_array(image_array):
    """
    Preprocess a numpy image array (e.g. from cv2.imread or webcam frames) for inference.
    Returns a PyTorch tensor with shape (1, 3, H, W).
    """
    try:
        # Convert BGR (OpenCV) to RGB
        img_rgb = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
        # Convert to PIL Image
        img_pil = Image.fromarray(img_rgb)
        val_transforms = get_val_transforms()
        tensor = val_transforms(img_pil)
        # Add batch dimension: (1, 3, H, W)
        return tensor.unsqueeze(0)
    except Exception as e:
        print(f"Error preprocessing image numpy array: {e}")
        return None
