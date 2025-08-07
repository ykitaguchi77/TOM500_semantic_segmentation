"""
Model factory for easy instantiation of segmentation models
"""

import torch.nn as nn
from typing import Optional, Dict, Any

from .unet import get_unet_model
from .deeplabv3plus import get_deeplabv3_model
from .hrnet import get_hrnet_model


AVAILABLE_MODELS = {
    # U-Net variants
    'unet': 'Standard U-Net with encoder-decoder architecture',
    'unet++': 'U-Net++ with nested skip connections',
    'attention_unet': 'U-Net with attention gates',
    
    # DeepLab variants
    'deeplabv3': 'DeepLabV3 with ASPP module',
    'deeplabv3+': 'DeepLabV3+ with encoder-decoder and ASPP',
    'deeplabv3plus': 'DeepLabV3+ with encoder-decoder and ASPP',
    'lightweight_deeplab': 'DeepLabV3+ with MobileNet backbone',
    
    # HRNet
    'hrnet': 'HRNetV2 - High-Resolution Network',
    'hrnetv2': 'HRNetV2 - High-Resolution Network',
    'hrnet_w32': 'HRNetV2 with width 32',
    'hrnet_w48': 'HRNetV2 with width 48'
}

# Default configurations for each model
DEFAULT_CONFIGS = {
    'unet': {
        'encoder_name': 'resnet34',
        'encoder_weights': 'imagenet',
        'decoder_channels': (256, 128, 64, 32, 16)
    },
    'unet++': {
        'encoder_name': 'resnet34',
        'encoder_weights': 'imagenet',
        'decoder_channels': (256, 128, 64, 32, 16)
    },
    'attention_unet': {
        'encoder_name': 'resnet34',
        'encoder_weights': 'imagenet',
        'decoder_channels': (256, 128, 64, 32, 16)
    },
    'deeplabv3': {
        'encoder_name': 'resnet50',
        'encoder_weights': 'imagenet',
        'encoder_output_stride': 16
    },
    'deeplabv3+': {
        'encoder_name': 'resnet50',
        'encoder_weights': 'imagenet',
        'encoder_output_stride': 16,
        'decoder_channels': 256
    },
    'deeplabv3plus': {
        'encoder_name': 'resnet50',
        'encoder_weights': 'imagenet',
        'encoder_output_stride': 16,
        'decoder_channels': 256
    },
    'lightweight_deeplab': {
        'encoder_name': 'mobilenet_v2',
        'encoder_weights': 'imagenet',
        'encoder_output_stride': 16,
        'decoder_channels': 128
    },
    'hrnet': {
        'width': 32
    },
    'hrnetv2': {
        'width': 32
    },
    'hrnet_w32': {
        'width': 32
    },
    'hrnet_w48': {
        'width': 48
    }
}


def create_model(
    model_name: str,
    in_channels: int = 1,
    classes: int = 10,
    encoder_name: Optional[str] = None,
    encoder_weights: Optional[str] = None,
    **kwargs
) -> nn.Module:
    """
    Create a segmentation model
    
    Args:
        model_name: Name of the model architecture
        in_channels: Number of input channels (1 for grayscale MRI)
        classes: Number of output classes (10 for TOM500)
        encoder_name: Optional encoder backbone name
        encoder_weights: Optional pretrained weights
        **kwargs: Additional model-specific arguments
        
    Returns:
        Model instance
        
    Raises:
        ValueError: If model_name is not recognized
    """
    model_name = model_name.lower()
    
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {list(AVAILABLE_MODELS.keys())}"
        )
    
    # Get default config
    config = DEFAULT_CONFIGS.get(model_name, {}).copy()
    
    # Override with provided arguments
    if encoder_name is not None:
        config['encoder_name'] = encoder_name
    if encoder_weights is not None:
        config['encoder_weights'] = encoder_weights
    
    # Update with additional kwargs
    config.update(kwargs)
    
    # Create model based on type
    if model_name in ['unet', 'unet++', 'unetplusplus', 'attention_unet', 'attn_unet']:
        # Map model names to unet types
        unet_type_map = {
            'unet': 'unet',
            'unet++': 'unet++',
            'unetplusplus': 'unet++',
            'attention_unet': 'attention_unet',
            'attn_unet': 'attention_unet'
        }
        return get_unet_model(
            model_type=unet_type_map[model_name],
            in_channels=in_channels,
            classes=classes,
            **config
        )
    
    elif model_name in ['deeplabv3', 'deeplabv3+', 'deeplabv3plus', 'lightweight_deeplab']:
        # Map model names to deeplab types
        deeplab_type_map = {
            'deeplabv3': 'deeplabv3',
            'deeplabv3+': 'deeplabv3plus',
            'deeplabv3plus': 'deeplabv3plus',
            'lightweight_deeplab': 'lightweight'
        }
        return get_deeplabv3_model(
            model_type=deeplab_type_map[model_name],
            in_channels=in_channels,
            classes=classes,
            **config
        )
    
    elif model_name in ['hrnet', 'hrnetv2', 'hrnet_w32', 'hrnet_w48']:
        # Set width based on model name
        if model_name == 'hrnet_w48':
            config['width'] = 48
        else:
            config.setdefault('width', 32)
        
        return get_hrnet_model(
            in_channels=in_channels,
            classes=classes,
            **config
        )
    
    else:
        raise ValueError(f"Model {model_name} not implemented")


def get_model_info(model_name: str) -> Dict[str, Any]:
    """
    Get information about a model
    
    Args:
        model_name: Name of the model
        
    Returns:
        Dictionary with model information
    """
    model_name = model_name.lower()
    
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model: {model_name}")
    
    return {
        'name': model_name,
        'description': AVAILABLE_MODELS[model_name],
        'default_config': DEFAULT_CONFIGS.get(model_name, {})
    }


def list_available_models() -> Dict[str, str]:
    """
    List all available models
    
    Returns:
        Dictionary of model names and descriptions
    """
    return AVAILABLE_MODELS.copy()


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count model parameters
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with parameter counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable
    
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': non_trainable,
        'total_mb': total * 4 / (1024 * 1024),  # Assuming float32
        'trainable_mb': trainable * 4 / (1024 * 1024)
    }