import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SPLIT_DATA_DIR, BATCH_SIZE, NUM_WORKERS, REPORTS_DIR, load_class_labels
from models.model import ActionClassifierModel
from preprocessing.augmentation import get_val_transforms

def evaluate_model(model_path, backbone="mobilenet_v3_small"):
    """
    Evaluates the model on the test dataset split, calculates metrics,
    and generates reports (Confusion Matrix, Precision/Recall).
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    test_dir = os.path.join(SPLIT_DATA_DIR, "test")
    if not os.path.exists(test_dir) or not os.listdir(test_dir):
        print(f"Error: Test directory '{test_dir}' is empty or does not exist.")
        return False
        
    classes = load_class_labels()
    
    # Dataloader
    test_dataset = ImageFolder(root=test_dir, transform=get_val_transforms())
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    # Initialize and load model
    model = ActionClassifierModel(num_classes=len(classes), backbone=backbone, pretrained=False)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded weights from {model_path} for evaluation.")
    else:
        print(f"Error: Model file '{model_path}' not found.")
        return False
        
    model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    # Calculate metrics
    report = classification_report(all_labels, all_preds, target_names=classes, zero_division=0)
    print("Evaluation Classification Report:")
    print(report)
    
    # Save text report
    report_path = os.path.join(REPORTS_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write("=== HUMAN VULNERABLE ACTION DETECTION CLASSIFICATION REPORT ===\n")
        f.write(f"Model: {model_path} ({backbone})\n\n")
        f.write(report)
    print(f"Report saved to {report_path}")
    
    # Confusion Matrix Plot
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title("Action Detection Confusion Matrix")
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    
    cm_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Confusion Matrix saved to {cm_path}")
    
    return True

if __name__ == "__main__":
    from config import BEST_MODEL_PATH
    evaluate_model(BEST_MODEL_PATH)
