import torch
import torch.nn as nn
from torchvision import models


def build_extractor(c):
    """Build feature extractor from torchvision models"""
    
    # Model definitions with correct weights parameter
    model_map = {
        'resnet18': (models.resnet18, models.ResNet18_Weights.DEFAULT),
        'resnet34': (models.resnet34, models.ResNet34_Weights.DEFAULT),
        'resnet50': (models.resnet50, models.ResNet50_Weights.DEFAULT),
        'resnext50_32x4d': (models.resnext50_32x4d, models.ResNeXt50_32X4D_Weights.DEFAULT),
        'wide_resnet50_2': (models.wide_resnet50_2, models.Wide_ResNet50_2_Weights.DEFAULT),
    }
    
    if c.extractor not in model_map:
        raise ValueError(f"Unknown extractor: {c.extractor}. Available: {list(model_map.keys())}")
    
    model_fn, weights = model_map[c.extractor]
    extractor = model_fn(weights=weights)
    extractor.eval()
    
    # Get output channels from feature layers
    output_channels = []
    if 'wide' in c.extractor:
        for i in range(3):
            layer = getattr(extractor, f'layer{i+1}')
            output_channels.append(layer[-1].conv3.out_channels)
    else:
        for i in range(3):
            layer = getattr(extractor, f'layer{i+1}')
            output_channels.append(layer[-1].conv2.out_channels)
            
    print(f"Extractor: {c.extractor}")
    print(f"Channels of extracted features: {output_channels}")
    return extractor, output_channels