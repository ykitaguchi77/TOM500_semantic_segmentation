"""
HRNet (High-Resolution Network) implementation for semantic segmentation
Note: segmentation_models_pytorch doesn't have HRNet, so we use a custom implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple


class BasicBlock(nn.Module):
    """Basic block for HRNet"""
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            residual = self.downsample(x)
        
        out += residual
        out = self.relu(out)
        
        return out


class HighResolutionModule(nn.Module):
    """High-Resolution Module for HRNet"""
    
    def __init__(
        self,
        num_branches: int,
        num_blocks: List[int],
        num_channels: List[int],
        multi_scale_output: bool = True
    ):
        super().__init__()
        self.num_branches = num_branches
        self.multi_scale_output = multi_scale_output
        
        self.branches = self._make_branches(num_branches, num_blocks, num_channels)
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(inplace=True)
    
    def _make_branches(
        self,
        num_branches: int,
        num_blocks: List[int],
        num_channels: List[int]
    ) -> nn.ModuleList:
        branches = []
        for i in range(num_branches):
            branch = []
            for j in range(num_blocks[i]):
                branch.append(BasicBlock(num_channels[i], num_channels[i]))
            branches.append(nn.Sequential(*branch))
        return nn.ModuleList(branches)
    
    def _make_fuse_layers(self) -> nn.ModuleList:
        if self.num_branches == 1:
            return None
        
        num_branches = self.num_branches
        fuse_layers = []
        
        for i in range(num_branches if self.multi_scale_output else 1):
            fuse_layer = []
            for j in range(num_branches):
                if j > i:
                    # Upsample
                    fuse_layer.append(nn.Sequential(
                        nn.Conv2d(self.branches[j][0].conv1.in_channels,
                                 self.branches[i][0].conv1.in_channels, 1, 1, 0, bias=False),
                        nn.BatchNorm2d(self.branches[i][0].conv1.in_channels),
                        nn.Upsample(scale_factor=2**(j-i), mode='nearest')
                    ))
                elif j == i:
                    # Same resolution
                    fuse_layer.append(None)
                else:
                    # Downsample
                    conv_layers = []
                    for k in range(i-j):
                        if k == i - j - 1:
                            conv_layers.append(nn.Sequential(
                                nn.Conv2d(self.branches[j][0].conv1.in_channels,
                                         self.branches[i][0].conv1.in_channels,
                                         3, 2, 1, bias=False),
                                nn.BatchNorm2d(self.branches[i][0].conv1.in_channels)
                            ))
                        else:
                            conv_layers.append(nn.Sequential(
                                nn.Conv2d(self.branches[j][0].conv1.in_channels,
                                         self.branches[j][0].conv1.in_channels,
                                         3, 2, 1, bias=False),
                                nn.BatchNorm2d(self.branches[j][0].conv1.in_channels),
                                nn.ReLU(inplace=True)
                            ))
                    fuse_layer.append(nn.Sequential(*conv_layers))
            fuse_layers.append(nn.ModuleList(fuse_layer))
        
        return nn.ModuleList(fuse_layers)
    
    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        for i in range(self.num_branches):
            x[i] = self.branches[i](x[i])
        
        if self.fuse_layers is not None:
            x_fuse = []
            for i in range(len(self.fuse_layers)):
                y = x[0] if i == 0 else self.fuse_layers[i][0](x[0])
                for j in range(1, self.num_branches):
                    if i == j:
                        y = y + x[j]
                    else:
                        y = y + self.fuse_layers[i][j](x[j])
                x_fuse.append(self.relu(y))
            x = x_fuse
        
        return x


class HRNetV2(nn.Module):
    """
    HRNetV2 for semantic segmentation
    Simplified version focusing on multi-resolution fusion
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        classes: int = 10,
        width: int = 32,
        activation: Optional[str] = None
    ):
        """
        Args:
            in_channels: Number of input channels (1 for grayscale MRI)
            classes: Number of output classes (10 for TOM500)
            width: Base width of the network (32 or 48)
            activation: Activation function for output layer
        """
        super().__init__()
        
        self.classes = classes
        self.width = width
        
        # Stem network
        self.conv1 = nn.Conv2d(in_channels, 64, 3, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, 2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        
        # Stage 1
        self.stage1 = nn.Sequential(
            BasicBlock(64, width, 1),
            BasicBlock(width, width, 1),
            BasicBlock(width, width, 1),
            BasicBlock(width, width, 1)
        )
        
        # Transition 1 -> Create 2 branches
        self.transition1 = self._make_transition([width], [width, width*2])
        
        # Stage 2 - 2 branches
        self.stage2 = HighResolutionModule(
            num_branches=2,
            num_blocks=[4, 4],
            num_channels=[width, width*2],
            multi_scale_output=True
        )
        
        # Transition 2 -> Create 3 branches
        self.transition2 = self._make_transition([width, width*2], [width, width*2, width*4])
        
        # Stage 3 - 3 branches
        self.stage3 = HighResolutionModule(
            num_branches=3,
            num_blocks=[4, 4, 4],
            num_channels=[width, width*2, width*4],
            multi_scale_output=True
        )
        
        # Transition 3 -> Create 4 branches
        self.transition3 = self._make_transition(
            [width, width*2, width*4],
            [width, width*2, width*4, width*8]
        )
        
        # Stage 4 - 4 branches
        self.stage4 = HighResolutionModule(
            num_branches=4,
            num_blocks=[4, 4, 4, 4],
            num_channels=[width, width*2, width*4, width*8],
            multi_scale_output=True
        )
        
        # Final layer - fuse all resolutions
        last_inp_channels = sum([width, width*2, width*4, width*8])
        self.last_layer = nn.Sequential(
            nn.Conv2d(last_inp_channels, last_inp_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(last_inp_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(last_inp_channels, classes, 1, 1, 0)
        )
        
        # Activation
        if activation == 'softmax':
            self.activation = nn.Softmax(dim=1)
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        else:
            self.activation = None
    
    def _make_transition(
        self,
        channels_pre: List[int],
        channels_cur: List[int]
    ) -> nn.ModuleList:
        """Make transition layers between stages"""
        num_branches_pre = len(channels_pre)
        num_branches_cur = len(channels_cur)
        
        transition_layers = []
        for i in range(num_branches_cur):
            if i < num_branches_pre:
                if channels_cur[i] != channels_pre[i]:
                    # Channel change
                    transition_layers.append(nn.Sequential(
                        nn.Conv2d(channels_pre[i], channels_cur[i], 3, 1, 1, bias=False),
                        nn.BatchNorm2d(channels_cur[i]),
                        nn.ReLU(inplace=True)
                    ))
                else:
                    # Same channel
                    transition_layers.append(None)
            else:
                # New branch - downsample
                conv_layers = []
                for j in range(i - num_branches_pre + 1):
                    in_channels = channels_pre[-1] if j == 0 else channels_cur[i]
                    out_channels = channels_cur[i]
                    conv_layers.append(nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, 3, 2, 1, bias=False),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True)
                    ))
                transition_layers.append(nn.Sequential(*conv_layers))
        
        return nn.ModuleList(transition_layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Output segmentation map (B, classes, H, W)
        """
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        # Stage 1
        x = self.stage1(x)
        
        # Transition 1
        x_list = []
        for i in range(len(self.transition1)):
            if self.transition1[i] is not None:
                x_list.append(self.transition1[i](x))
            else:
                x_list.append(x)
        
        # Stage 2
        x_list = self.stage2(x_list)
        
        # Transition 2
        x_temp = []
        for i in range(len(self.transition2)):
            if i < len(x_list):
                if self.transition2[i] is not None:
                    x_temp.append(self.transition2[i](x_list[i]))
                else:
                    x_temp.append(x_list[i])
            else:
                x_temp.append(self.transition2[i](x_list[-1]))
        x_list = x_temp
        
        # Stage 3
        x_list = self.stage3(x_list)
        
        # Transition 3
        x_temp = []
        for i in range(len(self.transition3)):
            if i < len(x_list):
                if self.transition3[i] is not None:
                    x_temp.append(self.transition3[i](x_list[i]))
                else:
                    x_temp.append(x_list[i])
            else:
                x_temp.append(self.transition3[i](x_list[-1]))
        x_list = x_temp
        
        # Stage 4
        x_list = self.stage4(x_list)
        
        # Upsample all to highest resolution and concatenate
        x0_h, x0_w = x_list[0].shape[2], x_list[0].shape[3]
        x1 = F.interpolate(x_list[1], size=(x0_h, x0_w), mode='bilinear', align_corners=False)
        x2 = F.interpolate(x_list[2], size=(x0_h, x0_w), mode='bilinear', align_corners=False)
        x3 = F.interpolate(x_list[3], size=(x0_h, x0_w), mode='bilinear', align_corners=False)
        
        x = torch.cat([x_list[0], x1, x2, x3], dim=1)
        
        # Final layer
        x = self.last_layer(x)
        
        # Upsample to original size
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)
        
        if self.activation is not None:
            x = self.activation(x)
        
        return x
    
    def get_params_groups(self) -> List[Dict]:
        """
        Get parameter groups for differential learning rates
        
        Returns:
            List of parameter groups
        """
        stem_params = []
        stage_params = []
        head_params = []
        
        for name, param in self.named_parameters():
            if 'conv1' in name or 'conv2' in name or 'bn1' in name or 'bn2' in name:
                stem_params.append(param)
            elif 'last_layer' in name:
                head_params.append(param)
            else:
                stage_params.append(param)
        
        return [
            {'params': stem_params, 'lr_mult': 0.1},   # Lower LR for stem
            {'params': stage_params, 'lr_mult': 1.0},  # Normal LR for stages
            {'params': head_params, 'lr_mult': 1.0}    # Normal LR for head
        ]


def get_hrnet_model(
    in_channels: int = 1,
    classes: int = 10,
    width: int = 32,
    **kwargs
) -> nn.Module:
    """
    Factory function to create HRNet model
    
    Args:
        in_channels: Number of input channels
        classes: Number of output classes
        width: Base width of the network (32 or 48)
        **kwargs: Additional arguments
        
    Returns:
        HRNet model instance
    """
    return HRNetV2(
        in_channels=in_channels,
        classes=classes,
        width=width,
        **kwargs
    )