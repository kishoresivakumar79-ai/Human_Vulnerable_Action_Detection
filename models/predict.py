import os
import sys
# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from models.model import ActionClassifierModel
from preprocessing.image_preprocessing import preprocess_image_path, preprocess_numpy_array
from config import BEST_MODEL_PATH, load_class_labels

class ActionPredictor:
    def __init__(self, model_path=BEST_MODEL_PATH, backbone="mobilenet_v3_small"):
        """
        Class to load weights and make predictions using the trained PyTorch model.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes = load_class_labels()
        
        self.model = ActionClassifierModel(
            num_classes=len(self.classes),
            backbone=backbone,
            pretrained=False
        )
        
        if os.path.exists(model_path):
            try:
                # Load weights onto appropriate device (handles CPU-only systems safely)
                state_dict = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                print(f"Successfully loaded model weights from {model_path}")
            except Exception as e:
                print(f"Error loading model weights: {e}")
        else:
            print(f"Warning: Model weights file {model_path} not found. Predictor initialized with random weights.")
            
        self.model.to(self.device)
        self.model.eval()

    def predict_image_path(self, image_path):
        """
        Predict the action class for an image file path.
        Returns: (class_name, confidence, probabilities_dict)
        """
        tensor = preprocess_image_path(image_path)
        if tensor is None:
            return None, 0.0, {}
            
        return self._infer(tensor)

    def predict_numpy_array(self, img_array):
        """
        Predict the action class for a numpy array (e.g. from OpenCV camera or video frame).
        Returns: (class_name, confidence, probabilities_dict)
        """
        tensor = preprocess_numpy_array(img_array)
        if tensor is None:
            return None, 0.0, {}
            
        return self._infer(tensor)

    def _infer(self, tensor):
        """
        Internal method to execute forward pass.
        """
        tensor = tensor.to(self.device)
        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
            
        # Get highest probability index
        conf, index = torch.max(probabilities, 0)
        conf = conf.item()
        predicted_class = self.classes[index.item()]
        
        # Create a dictionary of all class probabilities
        probs_dict = {self.classes[i]: probabilities[i].item() for i in range(len(self.classes))}
        
        return predicted_class, conf, probs_dict

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        predictor = ActionPredictor()
        image_path = sys.argv[1]
        c, conf, probs = predictor.predict_image_path(image_path)
        print(f"Result: {c} ({conf*100:.2f}%)")
        print("All probabilities:", probs)
    else:
        print("Usage: python predict.py <image_path>")
