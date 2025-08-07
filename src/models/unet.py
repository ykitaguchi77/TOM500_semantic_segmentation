"""
U-Net implementation using segmentation_models_pytorch
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import Optional, List, Dict, Any


class UNet(nn.Module):
    """
    U-Net model wrapper using segmentation_models_pytorch
    """
    
    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 1,
        classes: int = 10,
        activation: Optional[str] = None,
        decoder_channels: List[int] = (256, 128, 64, 32, 16),
        decoder_use_batchnorm: bool = True,
        decoder_attention_type: Optional[str] = None,
        aux_params: Optional[Dict[str, Any]] = None
    ):
        """
        Args:
            encoder_name: Encoder backbone name
            encoder_weights: Pretrained weights to use
            in_channels: Number of input channels (1 for grayscale MRI)
            classes: Number of output classes (10 for TOM500)
            activation: Activation function for output layer
            decoder_channels: Number of channels in decoder blocks
            decoder_use_batchnorm: Whether to use batch normalization
            decoder_attention_type: Attention type ('scse' or None)
            aux_params: Auxiliary output parameters
        """
        super().__init__()
        
        self.encoder_name = encoder_name
        self.classes = classes
        
        # Create U-Net model using segmentation_models_pytorch
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            decoder_channels=decoder_channels,
            decoder_use_batchnorm=decoder_use_batchnorm,
            decoder_attention_type=decoder_attention_type,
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
            {'params': encoder_params, 'lr_mult': 0.1},  # Lower LR for pretrained encoder
            {'params': decoder_params, 'lr_mult': 1.0}   # Normal LR for decoder
        ]


class UNetPlusPlus(nn.Module):
    """
    U-Net++ (Nested U-Net) implementation
    """
    
    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 1,
        classes: int = 10,
        activation: Optional[str] = None,
        decoder_channels: List[int] = (256, 128, 64, 32, 16),
        decoder_use_batchnorm: bool = True,
        decoder_attention_type: Optional[str] = None
    ):
        """
        Args:
            encoder_name: Encoder backbone name
            encoder_weights: Pretrained weights to use
            in_channels: Number of input channels
            classes: Number of output classes
            activation: Activation function for output layer
            decoder_channels: Number of channels in decoder blocks
            decoder_use_batchnorm: Whether to use batch normalization
            decoder_attention_type: Attention type ('scse' or None)
        """
        super().__init__()
        
        self.encoder_name = encoder_name
        self.classes = classes
        
        # Create U-Net++ model using segmentation_models_pytorch
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            decoder_channels=decoder_channels,
            decoder_use_batchnorm=decoder_use_batchnorm,
            decoder_attention_type=decoder_attention_type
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


class AttentionUNet(nn.Module):
    """
    Attention U-Net with SCSE (Spatial and Channel Squeeze & Excitation) modules
    """
    
    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 1,
        classes: int = 10,
        activation: Optional[str] = None,
        decoder_channels: List[int] = (256, 128, 64, 32, 16)
    ):
        """
        Args:
            encoder_name: Encoder backbone name
            encoder_weights: Pretrained weights to use
            in_channels: Number of input channels
            classes: Number of output classes
            activation: Activation function for output layer
            decoder_channels: Number of channels in decoder blocks
        """
        super().__init__()
        
        self.encoder_name = encoder_name
        self.classes = classes
        
        # Create U-Net with attention using segmentation_models_pytorch
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
            decoder_channels=decoder_channels,
            decoder_use_batchnorm=True,
            decoder_attention_type='scse'  # Use SCSE attention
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


def get_unet_model(
    model_type: str = "unet",
    encoder_name: str = "resnet34",
    encoder_weights: Optional[str] = "imagenet",
    in_channels: int = 1,
    classes: int = 10,
    **kwargs
) -> nn.Module:
    """
    Factory function to create U-Net variants
    
    Args:
        model_type: Type of U-Net ('unet', 'unet++', 'attention_unet')
        encoder_name: Encoder backbone name
        encoder_weights: Pretrained weights
        in_channels: Number of input channels
        classes: Number of output classes
        **kwargs: Additional model-specific arguments
        
    Returns:
        U-Net model instance
    """
    model_types = {
        'unet': UNet,
        'unet++': UNetPlusPlus,
        'unetplusplus': UNetPlusPlus,
        'attention_unet': AttentionUNet,
        'attn_unet': AttentionUNet
    }
    
    model_type = model_type.lower()
    if model_type not in model_types:
        raise ValueError(f"Unknown model type: {model_type}. "
                        f"Available: {list(model_types.keys())}")
    
    model_class = model_types[model_type]
    return model_class(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        **kwargs
    )