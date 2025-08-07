"""
DeepLabV3+ implementation using segmentation_models_pytorch
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import Optional, List, Dict, Any


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ model wrapper using segmentation_models_pytorch
    """
    
    def __init__(
        self,
        encoder_name: str = "resnet50",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 1,
        classes: int = 10,
        activation: Optional[str] = None,
        encoder_depth: int = 5,
        encoder_output_stride: int = 16,
        decoder_channels: int = 256,
        decoder_atrous_rates: tuple = (12, 24, 36),
        upsampling: int = 4,
        aux_params: Optional[Dict[str, Any]] = None
    ):
        """
        Args:
            encoder_name: Encoder backbone name
            encoder_weights: Pretrained weights to use
            in_channels: Number of input channels (1 for grayscale MRI)
            classes: Number of output classes (10 for TOM500)
            activation: Activation function for output layer
            encoder_depth: Encoder depth (number of stages)
            encoder_output_stride: Output stride of encoder
            decoder_channels: Number of channels in decoder
            decoder_atrous_rates: Atrous rates for ASPP module
            upsampling: Upsampling factor
            aux_params: Auxiliary output parameters
        """
        super().__init__()
        
        self.encoder_name = encoder_name
        self.classes = classes
        
        # Create DeepLabV3+ model using segmentation_models_pytorch
        self.model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            encoder_depth=encoder_depth,
            encoder_output_stride=encoder_output_stride,
            decoder_channels=decoder_channels,
            decoder_atrous_rates=decoder_atrous_rates,
            upsampling=upsampling,
            aux_params=aux_params
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Output segmentation map (B, classes, H, W)
        """
        return self.model(x)
    
    def get_params_groups(self) -> List[Dict]:
        """
        Get parameter groups for differential learning rates
        
        Returns:
            List of parameter groups
        """
        encoder_params = []
        decoder_params = []
        aspp_params = []
        
        for name, param in self.model.named_parameters():
            if 'encoder' in name:
                encoder_params.append(param)
            elif 'segmentation_head' in name or 'decoder' in name:
                decoder_params.append(param)
            else:
                aspp_params.append(param)
        
        return [
            {'params': encoder_params, 'lr_mult': 0.1},  # Lower LR for pretrained encoder
            {'params': decoder_params, 'lr_mult': 1.0},  # Normal LR for decoder
            {'params': aspp_params, 'lr_mult': 1.0}      # Normal LR for ASPP
        ]


class DeepLabV3(nn.Module):
    """
    DeepLabV3 model (without the plus decoder)
    """
    
    def __init__(
        self,
        encoder_name: str = "resnet50",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 1,
        classes: int = 10,
        activation: Optional[str] = None,
        encoder_depth: int = 5,
        encoder_output_stride: int = 16,
        decoder_channels: int = 256,
        upsampling: int = 8,
        aux_params: Optional[Dict[str, Any]] = None
    ):
        """
        Args:
            encoder_name: Encoder backbone name
            encoder_weights: Pretrained weights to use
            in_channels: Number of input channels
            classes: Number of output classes
            activation: Activation function for output layer
            encoder_depth: Encoder depth
            encoder_output_stride: Output stride of encoder
            decoder_channels: Number of channels in decoder
            upsampling: Upsampling factor
            aux_params: Auxiliary output parameters
        """
        super().__init__()
        
        self.encoder_name = encoder_name
        self.classes = classes
        
        # Create DeepLabV3 model using segmentation_models_pytorch
        self.model = smp.DeepLabV3(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            encoder_depth=encoder_depth,
            encoder_output_stride=encoder_output_stride,
            decoder_channels=decoder_channels,
            upsampling=upsampling,
            aux_params=aux_params
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Output segmentation map (B, classes, H, W)
        """
        return self.model(x)
    
    def get_params_groups(self) -> List[Dict]:
        """
        Get parameter groups for differential learning rates
        
        Returns:
            List of parameter groups
        """
        encoder_params = []
        decoder_params = []
        
        for name, param in self.model.named_parameters():
            if 'encoder' in name:
                encoder_params.append(param)
            else:
                decoder_params.append(param)
        
        return [
            {'params': encoder_params, 'lr_mult': 0.1},
            {'params': decoder_params, 'lr_mult': 1.0}
        ]


class LightweightASPP(nn.Module):
    """
    Lightweight DeepLabV3+ with MobileNet backbone for faster inference
    """
    
    def __init__(
        self,
        encoder_name: str = "mobilenet_v2",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 1,
        classes: int = 10,
        activation: Optional[str] = None,
        encoder_output_stride: int = 16,
        decoder_channels: int = 128,
        decoder_atrous_rates: tuple = (6, 12, 18)
    ):
        """
        Args:
            encoder_name: Encoder backbone name (mobilenet variants)
            encoder_weights: Pretrained weights to use
            in_channels: Number of input channels
            classes: Number of output classes
            activation: Activation function for output layer
            encoder_output_stride: Output stride of encoder
            decoder_channels: Number of channels in decoder
            decoder_atrous_rates: Atrous rates for ASPP module
        """
        super().__init__()
        
        self.encoder_name = encoder_name
        self.classes = classes
        
        # Create lightweight DeepLabV3+ with MobileNet
        self.model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            encoder_output_stride=encoder_output_stride,
            decoder_channels=decoder_channels,
            decoder_atrous_rates=decoder_atrous_rates,
            upsampling=4
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Output segmentation map (B, classes, H, W)
        """
        return self.model(x)
    
    def get_params_groups(self) -> List[Dict]:
        """
        Get parameter groups for differential learning rates
        
        Returns:
            List of parameter groups
        """
        encoder_params = []
        decoder_params = []
        
        for name, param in self.model.named_parameters():
            if 'encoder' in name:
                encoder_params.append(param)
            else:
                decoder_params.append(param)
        
        return [
            {'params': encoder_params, 'lr_mult': 0.1},
            {'params': decoder_params, 'lr_mult': 1.0}
        ]


def get_deeplabv3_model(
    model_type: str = "deeplabv3plus",
    encoder_name: str = "resnet50",
    encoder_weights: Optional[str] = "imagenet",
    in_channels: int = 1,
    classes: int = 10,
    **kwargs
) -> nn.Module:
    """
    Factory function to create DeepLabV3 variants
    
    Args:
        model_type: Type of DeepLab ('deeplabv3', 'deeplabv3plus', 'lightweight')
        encoder_name: Encoder backbone name
        encoder_weights: Pretrained weights
        in_channels: Number of input channels
        classes: Number of output classes
        **kwargs: Additional model-specific arguments
        
    Returns:
        DeepLabV3 model instance
    """
    model_types = {
        'deeplabv3': DeepLabV3,
        'deeplabv3plus': DeepLabV3Plus,
        'deeplabv3+': DeepLabV3Plus,
        'lightweight': LightweightASPP,
        'mobilenet': LightweightASPP
    }
    
    model_type = model_type.lower()
    if model_type not in model_types:
        raise ValueError(f"Unknown model type: {model_type}. "
                        f"Available: {list(model_types.keys())}")
    
    model_class = model_types[model_type]
    
    # Use MobileNet for lightweight version
    if model_type in ['lightweight', 'mobilenet']:
        encoder_name = kwargs.pop('encoder_name', 'mobilenet_v2')
    
    return model_class(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        **kwargs
    )