import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    SPLIT_DATA_DIR, BATCH_SIZE, LEARNING_RATE, EPOCHS, NUM_WORKERS,
    BEST_MODEL_PATH, LAST_MODEL_PATH, create_required_directories, load_class_labels
)
from models.model import ActionClassifierModel
from preprocessing.augmentation import get_train_transforms, get_val_transforms
from utils.visualization import plot_training_history
from utils.logger import setup_logger

logger = setup_logger("train_model")

def train_classifier(backbone="mobilenet_v3_small", epochs=EPOCHS, lr=LEARNING_RATE, batch_size=BATCH_SIZE, progress_callback=None):
    """
    Train the human action classifier model.
    
    Args:
        backbone (str): Model backbone architecture ('mobilenet_v3_small' or 'resnet18').
        epochs (int): Number of epochs to train.
        lr (float): Optimizer learning rate.
        batch_size (int): Training batch size.
        progress_callback (function): Optional callback function for UI integrations (e.g., Streamlit).
    """
    create_required_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")
    
    train_dir = os.path.join(SPLIT_DATA_DIR, "train")
    val_dir = os.path.join(SPLIT_DATA_DIR, "validation")
    
    if not os.path.exists(train_dir) or not os.listdir(train_dir):
        logger.error(f"Train directory '{train_dir}' is empty. Run dataset split first.")
        return False
        
    # Datasets and loaders
    train_dataset = ImageFolder(root=train_dir, transform=get_train_transforms())
    val_dataset = ImageFolder(root=val_dir, transform=get_val_transforms())
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    
    classes = train_dataset.classes
    num_classes = len(classes)
    logger.info(f"Loaded {num_classes} classes for training: {classes}")
    logger.info(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    
    # Initialize model
    model = ActionClassifierModel(num_classes=num_classes, backbone=backbone, pretrained=True)
    model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)
    
    # Track metrics
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }
    
    best_val_loss = float("inf")
    patience = 5
    epochs_no_improve = 0
    
    for epoch in range(epochs):
        start_time = time.time()
        
        # --- TRAINING PHASE ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        epoch_train_loss = running_loss / len(train_dataset)
        epoch_train_acc = correct_train / total_train
        
        # --- VALIDATION PHASE ---
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
        epoch_val_loss = running_val_loss / len(val_dataset)
        epoch_val_acc = correct_val / total_val
        
        # Adjust learning rate based on val loss
        scheduler.step(epoch_val_loss)
        
        # Save metrics history
        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)
        
        epoch_time = time.time() - start_time
        epoch_info = (f"Epoch {epoch+1}/{epochs} ({epoch_time:.1f}s) | "
                      f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc*100:.2f}% | "
                      f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc*100:.2f}%")
        logger.info(epoch_info)
        
        # Trigger Streamlit callback if provided
        if progress_callback:
            progress_callback(epoch + 1, epochs, epoch_train_loss, epoch_train_acc, epoch_val_loss, epoch_val_acc)
            
        # Save last checkpoint
        try:
            torch.save(model.state_dict(), LAST_MODEL_PATH)
        except Exception as e:
            logger.error(f"Failed to save last model checkpoint: {e}")
            
        # Check if validation loss improved
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_no_improve = 0
            try:
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                logger.info(f"--> Saved new BEST model checkpoint to {BEST_MODEL_PATH}")
            except Exception as e:
                logger.error(f"Failed to save best model checkpoint: {e}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(f"Early stopping triggered! No validation loss improvement for {patience} epochs.")
                break
                
    # Plot curves after training ends
    try:
        plot_training_history(history)
        logger.info("Training curve plot saved successfully.")
    except Exception as e:
        logger.error(f"Could not generate training curve plot: {e}")
        
    logger.info("Training completed.")
    return True

if __name__ == "__main__":
    # Default training run
    train_classifier()
