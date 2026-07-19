import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
from config import BEST_MODEL_PATH
from preprocessing.dataset_split import split_dataset
from models.train_model import train_classifier
from utils.metrics import evaluate_model
from detection.image_detection import process_single_image
from detection.video_detection import process_video_file
from detection.webcam_detection import start_webcam_detection

def main():
    parser = argparse.ArgumentParser(description="Human Vulnerable Action Detection System")
    
    # Execution modes
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--split", action="store_true", help="Split the raw dataset under Dataset/ into train/val/test splits")
    group.add_argument("--train", action="store_true", help="Train the PyTorch action classification model")
    group.add_argument("--evaluate", action="store_true", help="Evaluate the model performance on the test dataset split")
    group.add_argument("--image", type=str, metavar="PATH", help="Run detection and action classification on a static image file")
    group.add_argument("--video", type=str, metavar="PATH", help="Run detection and action classification on a video file")
    group.add_argument("--webcam", action="store_true", help="Run real-time detection and action classification on local webcam feed")
    
    # Model parameters
    parser.add_argument("--backbone", type=str, default="mobilenet_v3_small", choices=["mobilenet_v3_small", "resnet18"],
                        help="Neural network architecture backbone (default: mobilenet_v3_small)")
    parser.add_argument("--model-path", type=str, default=BEST_MODEL_PATH,
                        help=f"Path to PyTorch model weights (default: {BEST_MODEL_PATH})")
    
    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Optimizer learning rate")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    
    args = parser.parse_args()
    
    if args.split:
        print("Running dataset split...")
        split_dataset()
        
    elif args.train:
        print(f"Starting model training (Backbone: {args.backbone}, Epochs: {args.epochs})...")
        train_classifier(backbone=args.backbone, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size)
        
    elif args.evaluate:
        print(f"Evaluating model '{args.model_path}' on test split...")
        evaluate_model(model_path=args.model_path, backbone=args.backbone)
        
    elif args.image:
        print(f"Running detection on image: {args.image}")
        process_single_image(args.image, model_path=args.model_path, backbone=args.backbone)
        
    elif args.video:
        print(f"Running detection on video: {args.video}")
        process_video_file(args.video, model_path=args.model_path, backbone=args.backbone)
        
    elif args.webcam:
        print("Starting real-time webcam detection (Press 'q' in the camera window to quit)...")
        start_webcam_detection(model_path=args.model_path, backbone=args.backbone)

if __name__ == "__main__":
    main()
