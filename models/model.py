import torch
import torch.nn as nn
import torchvision.models as models

class ActionClassifierModel(nn.Module):
    def __init__(self, num_classes=8, backbone="mobilenet_v3_small", pretrained=True):
        """
        PyTorch Image Classifier for Human Actions.
        
        Args:
            num_classes (int): Number of action classes.
            backbone (str): Name of the pretrained backbone ("mobilenet_v3_small" or "resnet18").
            pretrained (bool): Whether to use pretrained ImageNet weights.
        """
        super(ActionClassifierModel, self).__init__()
        self.backbone_name = backbone.lower()
        
        if self.backbone_name == "mobilenet_v3_small":
            # Load MobileNetV3 Small (very efficient for CPU)
            if pretrained:
                try:
                    weights = models.MobileNet_V3_Small_Weights.DEFAULT
                    self.model = models.mobilenet_v3_small(weights=weights)
                    print("Loaded pretrained weights for MobileNetV3-Small.")
                except Exception as e:
                    print(f"Warning: Failed to download pretrained weights ({e}). Falling back to scratch initialization.")
                    self.model = models.mobilenet_v3_small()
            else:
                self.model = models.mobilenet_v3_small()
                
            in_features = self.model.classifier[3].in_features
            self.model.classifier[3] = nn.Linear(in_features, num_classes)
            
        elif self.backbone_name == "resnet18":
            # Load ResNet18
            if pretrained:
                try:
                    weights = models.ResNet18_Weights.DEFAULT
                    self.model = models.resnet18(weights=weights)
                    print("Loaded pretrained weights for ResNet18.")
                except Exception as e:
                    print(f"Warning: Failed to download pretrained weights ({e}). Falling back to scratch initialization.")
                    self.model = models.resnet18()
            else:
                self.model = models.resnet18()
                
            in_features = self.model.fc.in_features
            self.model.fc = nn.Linear(in_features, num_classes)
            
        else:
            raise ValueError(f"Unsupported backbone: {backbone}. Choose 'mobilenet_v3_small' or 'resnet18'.")

    def forward(self, x):
        return self.model(x)

if __name__ == "__main__":
    # Test model forward pass with dummy data
    dummy_input = torch.randn(2, 3, 224, 224)
    model = ActionClassifierModel(num_classes=8, backbone="mobilenet_v3_small")
    output = model(dummy_input)
    print(f"MobileNetV3 Small output shape: {output.shape}")
    
    model_resnet = ActionClassifierModel(num_classes=8, backbone="resnet18")
    output_resnet = model_resnet(dummy_input)
    print(f"ResNet18 output shape: {output_resnet.shape}")
