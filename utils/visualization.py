import os
import cv2
import matplotlib.pyplot as plt
from config import REPORTS_DIR

def plot_training_history(history):
    """
    Plots training and validation loss/accuracy curves.
    Saves the figure to REPORTS_DIR/learning_curves.png.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # 1. Loss Curve
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], 'r-o', label="Train Loss")
    plt.plot(epochs, history["val_loss"], 'b-s', label="Val Loss")
    plt.title("Training & Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    
    # 2. Accuracy Curve
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], 'r-o', label="Train Acc")
    plt.plot(epochs, history["val_acc"], 'b-s', label="Val Acc")
    plt.title("Training & Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    save_path = os.path.join(REPORTS_DIR, "learning_curves.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training plots saved to {save_path}")

def draw_detection_overlay(frame, bbox, label, confidence):
    """
    Draws a styled bounding box and classification banner on an OpenCV frame.
    
    Args:
        frame (np.ndarray): The OpenCV image.
        bbox (tuple): (x, y, w, h) bounding box coordinates.
        label (str): Class label.
        confidence (float): Classification confidence.
    """
    x, y, w, h = bbox
    
    # Define aesthetic colors (modern slate-blue primary, light text)
    box_color = (0, 165, 255)  # Orange accent
    text_color = (255, 255, 255)
    bg_color = (0, 165, 255)
    
    # Draw double bounding box (inner thin, outer thick corners) for clean design
    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
    
    # Text banner
    text_str = f"{label.upper()} ({confidence*100:.1f}%)"
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.55
    thickness = 1
    
    (text_w, text_h), baseline = cv2.getTextSize(text_str, font, font_scale, thickness)
    
    # Draw label background box above bounding box
    banner_y = max(y - text_h - 10, 0)
    cv2.rectangle(frame, (x, banner_y), (x + text_w + 10, banner_y + text_h + 10), bg_color, -1)
    
    # Draw text
    cv2.putText(frame, text_str, (x + 5, banner_y + text_h + 4), font, font_scale, text_color, thickness, cv2.LINE_AA)
    
    return frame
