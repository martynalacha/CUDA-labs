import torch
import torch.nn as nn
from torchvision import models


"""
Adapts a pre-trained ResNet18 model for MNIST classification using Transfer Learning.
The function modifies the architecture to support 1-channel (grayscale) inputs and 
10-class outputs. It implements three distinct training strategies:

Strategies:
- 'from_scratch': All layers are trainable (fine-tuning the entire network).
- 'frozen': Acts as a feature extractor; only the modified input and output layers are updated.
- 'partial': Unfreezes the final residual block (layer4) and the head for better feature adaptation.

Args:
    mode (str): Training strategy ('frozen', 'from_scratch', or 'partial').
Returns:
    torch.nn.Module: The modified ResNet18 model.
"""

def get_resnet18_strategies(mode="frozen"):
    # Load model (Pre-trained)
    weights = None if mode == "from_scratch" else models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    
    # Fix input layer for MNIST (1 channel)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    
    # Fix output layer (10 classes)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)

    if mode == "from_scratch"or mode == "full_finetune":
        # Strategy 1: All weights trainable (requires_grad = True)
        for param in model.parameters():
            param.requires_grad = True

    elif mode == "frozen":
        # Strategy 2: Only last layer trainable
        for param in model.parameters():
            param.requires_grad = False
        # Unfreeze ONLY fc and conv1 (conv1 is needed to see the image)
        for param in model.fc.parameters(): param.requires_grad = True
        for param in model.conv1.parameters(): param.requires_grad = True

    elif mode == "partial":
        # Strategy 3: Unfreeze last few layers (layer4 + fc)
        # First freeze everything
        for param in model.parameters():
            param.requires_grad = False
        # Unfreeze layer4, fc, and conv1
        for param in model.layer4.parameters(): param.requires_grad = True
        for param in model.fc.parameters(): param.requires_grad = True
        for param in model.conv1.parameters(): param.requires_grad = True
            
    return model