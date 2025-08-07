"""
Loss functions for semantic segmentation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict


class DiceLoss(nn.Module):
    """
    Dice loss for semantic segmentation with class weight support
    """
    
    def __init__(
        self,
        smooth: float = 1.0,
        reduction: str = 'mean',
        ignore_index: int = -100,
        weight: Optional[torch.Tensor] = None,
        exclude_background: bool = True
    ):
        """
        Args:
            smooth: Smoothing factor to avoid division by zero
            reduction: Reduction method ('none', 'mean', 'sum')
            ignore_index: Index to ignore in loss computation
            weight: Class weights for handling imbalance
            exclude_background: Whether to exclude background class (class 0) from loss calculation
        """
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction
        self.ignore_index = ignore_index
        self.weight = weight
        self.exclude_background = exclude_background
    
    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            input: Predicted logits (B, C, H, W)
            target: Ground truth labels (B, H, W)
            
        Returns:
            Dice loss value
        """
        num_classes = input.shape[1]
        
        # Apply softmax to get probabilities
        input = F.softmax(input, dim=1)
        
        # One-hot encode target - ensure long type
        target_one_hot = F.one_hot(target.long(), num_classes=num_classes)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()
        
        # Move weight to same device if needed
        if self.weight is not None:
            if self.weight.device != input.device:
                self.weight = self.weight.to(input.device)
        
        # Calculate Dice coefficient for each class
        dice_scores = []
        start_idx = 1 if self.exclude_background else 0  # Skip background if specified
        for i in range(start_idx, num_classes):
            if i == self.ignore_index:
                continue
            
            input_i = input[:, i, :, :].contiguous().view(-1)
            target_i = target_one_hot[:, i, :, :].contiguous().view(-1)
            
            # Clamp predictions to avoid numerical issues
            input_i = torch.clamp(input_i, min=1e-7, max=1.0 - 1e-7)
            
            intersection = (input_i * target_i).sum()
            union = input_i.sum() + target_i.sum()
            
            dice = (2. * intersection + self.smooth) / (union + self.smooth)
            dice_loss = 1 - dice  # Convert to loss
            
            # Apply class weight if provided
            if self.weight is not None:
                dice_loss = dice_loss * self.weight[i]
            
            dice_scores.append(dice_loss)
        
        # Aggregate losses
        dice_loss = torch.stack(dice_scores)
        
        if self.reduction == 'mean':
            return dice_loss.mean()
        elif self.reduction == 'sum':
            return dice_loss.sum()
        else:
            return dice_loss


class FocalLoss(nn.Module):
    """
    Focal loss for addressing class imbalance
    """
    
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean',
        ignore_index: int = -100
    ):
        """
        Args:
            alpha: Class weights
            gamma: Focusing parameter
            reduction: Reduction method
            ignore_index: Index to ignore
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index
    
    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            input: Predicted logits (B, C, H, W)
            target: Ground truth labels (B, H, W)
            
        Returns:
            Focal loss value
        """
        # Get probabilities
        p = F.softmax(input, dim=1)
        
        # Get class probabilities
        ce_loss = F.cross_entropy(input, target, reduction='none', ignore_index=self.ignore_index)
        p_t = torch.gather(p, 1, target.unsqueeze(1)).squeeze(1)
        
        # Calculate focal loss
        focal_loss = ((1 - p_t) ** self.gamma) * ce_loss
        
        # Apply class weights if provided
        if self.alpha is not None:
            if self.alpha.device != focal_loss.device:
                self.alpha = self.alpha.to(focal_loss.device)
            
            alpha_t = self.alpha.gather(0, target.view(-1))
            focal_loss = focal_loss.view(-1) * alpha_t
            focal_loss = focal_loss.view(target.shape)
        
        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class CombinedLoss(nn.Module):
    """
    Combination of multiple loss functions
    """
    
    def __init__(
        self,
        losses: list,
        weights: Optional[list] = None
    ):
        """
        Args:
            losses: List of loss functions
            weights: Weights for each loss function
        """
        super().__init__()
        self.losses = nn.ModuleList(losses)
        
        if weights is None:
            weights = [1.0] * len(losses)
        self.weights = weights
    
    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Forward pass
        
        Args:
            input: Predicted logits
            target: Ground truth labels
            
        Returns:
            Total loss and dictionary of individual losses
        """
        total_loss = 0
        loss_dict = {}
        
        for i, (loss_fn, weight) in enumerate(zip(self.losses, self.weights)):
            loss = loss_fn(input, target)
            total_loss += weight * loss
            loss_dict[f'loss_{i}'] = loss.item()
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict


class WeightedCrossEntropyLoss(nn.Module):
    """
    Weighted cross-entropy loss for class imbalance
    """
    
    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        reduction: str = 'mean',
        ignore_index: int = -100
    ):
        """
        Args:
            weight: Class weights
            reduction: Reduction method
            ignore_index: Index to ignore
        """
        super().__init__()
        self.weight = weight
        self.reduction = reduction
        self.ignore_index = ignore_index
    
    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            input: Predicted logits (B, C, H, W)
            target: Ground truth labels (B, H, W)
            
        Returns:
            Loss value
        """
        return F.cross_entropy(
            input,
            target,
            weight=self.weight,
            reduction=self.reduction,
            ignore_index=self.ignore_index
        )


class DiceCELoss(nn.Module):
    """
    Combined Dice and Cross Entropy Loss with dynamic weighting
    This combination helps with gradient stability and better convergence
    """
    
    def __init__(
        self,
        dice_weight: float = 0.5,
        ce_weight: float = 0.5,
        smooth: float = 1.0,
        class_weights: Optional[torch.Tensor] = None,
        exclude_background: bool = True,
        ignore_index: int = -100,
        dynamic_weighting: bool = False,
        dice_delay_epochs: int = 20
    ):
        """
        Args:
            dice_weight: Weight for Dice loss component
            ce_weight: Weight for Cross Entropy loss component
            smooth: Smoothing factor for Dice loss
            class_weights: Class weights for CE loss (Dice typically doesn't use weights)
            exclude_background: Whether to exclude background from Dice loss
            ignore_index: Index to ignore in loss computation
            dynamic_weighting: Whether to use dynamic weighting based on epoch
            dice_delay_epochs: Number of epochs before starting to include Dice loss
        """
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dynamic_weighting = dynamic_weighting
        self.dice_delay_epochs = dice_delay_epochs
        self.current_epoch = 0
        
        # Initialize Dice loss (without class weights)
        self.dice_loss = DiceLoss(
            smooth=smooth,
            reduction='mean',
            ignore_index=ignore_index,
            weight=None,  # Dice loss typically doesn't use class weights
            exclude_background=exclude_background
        )
        
        # Initialize CE loss (with class weights)
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index,
            reduction='mean'
        )
    
    def set_epoch(self, epoch: int):
        """Set current epoch for dynamic weighting"""
        self.current_epoch = epoch
    
    def get_dynamic_weights(self) -> Tuple[float, float]:
        """Calculate dynamic weights based on current epoch"""
        if not self.dynamic_weighting:
            return self.dice_weight, self.ce_weight
        
        # Start with pure CE, gradually introduce Dice
        if self.current_epoch < self.dice_delay_epochs:
            # Pure CE for initial epochs
            return 0.0, 1.0
        else:
            # Gradually increase Dice weight after delay
            epochs_since_start = self.current_epoch - self.dice_delay_epochs
            # Sigmoid-like transition over 30 epochs
            transition_epochs = 30
            progress = min(epochs_since_start / transition_epochs, 1.0)
            
            # Smooth transition from CE to Dice+CE
            dice_w = self.dice_weight * progress
            ce_w = self.ce_weight + (1 - self.ce_weight) * (1 - progress)
            
            # Normalize weights
            total = dice_w + ce_w
            return dice_w / total, ce_w / total
    
    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            input: Predicted logits (B, C, H, W)
            target: Ground truth labels (B, H, W)
            
        Returns:
            Combined loss value
        """
        # Get dynamic weights
        dice_w, ce_w = self.get_dynamic_weights()
        
        # Calculate individual losses
        ce = self.ce_loss(input, target)
        
        if dice_w > 0:
            dice = self.dice_loss(input, target)
            total_loss = dice_w * dice + ce_w * ce
        else:
            total_loss = ce
        
        return total_loss


class AdaptivePhaseLoss(nn.Module):
    """
    Adaptive loss that switches from CE to CE+Dice based on convergence
    """
    
    def __init__(
        self,
        smooth: float = 1.0,
        class_weights: Optional[torch.Tensor] = None,
        exclude_background: bool = True,
        ignore_index: int = -100,
        phase1_patience: int = 10,
        transition_epochs: int = 10,
        final_dice_weight: float = 0.5,
        min_phase1_epochs: int = 20
    ):
        """
        Args:
            smooth: Smoothing factor for Dice loss
            class_weights: Class weights for CE loss
            exclude_background: Whether to exclude background from Dice loss
            ignore_index: Index to ignore in loss computation
            phase1_patience: Patience for phase 1 convergence detection
            transition_epochs: Number of epochs for gradual transition
            final_dice_weight: Final weight for Dice loss in phase 2
            min_phase1_epochs: Minimum number of epochs before allowing phase transition
        """
        super().__init__()
        
        # Phase management
        self.current_phase = "phase1"  # phase1, transition, phase2
        self.phase1_converged = False
        self.transition_start_epoch = None
        self.transition_epochs = transition_epochs
        self.final_dice_weight = final_dice_weight
        self.phase1_patience = phase1_patience
        self.min_phase1_epochs = min_phase1_epochs
        self.patience_counter = 0
        self.best_phase1_metric = float('inf')
        
        # Current epoch tracking
        self.current_epoch = 0
        
        # Initialize losses
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index,
            reduction='mean'
        )
        
        self.dice_loss = DiceLoss(
            smooth=smooth,
            reduction='mean',
            ignore_index=ignore_index,
            weight=None,
            exclude_background=exclude_background
        )
        
        # History for phase detection
        self.loss_history = []
        self.metric_history = []
    
    def set_epoch(self, epoch: int):
        """Set current epoch"""
        self.current_epoch = epoch
    
    def check_phase1_convergence(self, val_loss: float, val_dice: float) -> bool:
        """
        Check if phase 1 (CE only) has converged
        
        Args:
            val_loss: Validation loss
            val_dice: Validation Dice score
            
        Returns:
            True if converged
        """
        # Don't allow transition before minimum epochs
        if self.current_epoch < self.min_phase1_epochs:
            return False
        
        # Use validation loss for convergence detection
        if val_loss < self.best_phase1_metric:
            self.best_phase1_metric = val_loss
            self.patience_counter = 0
        else:
            self.patience_counter += 1
        
        # Check if patience exceeded (early stopping condition)
        if self.patience_counter >= self.phase1_patience:
            return True
        
        # Removed Dice threshold check - only use patience-based early stopping
        
        return False
    
    def update_phase(self, val_loss: float, val_dice: float):
        """
        Update phase based on validation metrics
        
        Args:
            val_loss: Validation loss
            val_dice: Validation Dice score
        """
        if self.current_phase == "phase1":
            if self.check_phase1_convergence(val_loss, val_dice):
                print(f"\n{'='*60}")
                print(f"Phase 1 converged at epoch {self.current_epoch}")
                print(f"Transitioning to Phase 2 (CE + Dice)")
                print(f"{'='*60}\n")
                self.current_phase = "transition"
                self.transition_start_epoch = self.current_epoch
                self.phase1_converged = True
        
        elif self.current_phase == "transition":
            epochs_in_transition = self.current_epoch - self.transition_start_epoch
            if epochs_in_transition >= self.transition_epochs:
                self.current_phase = "phase2"
                print(f"\nPhase 2 fully active (50% CE + 50% Dice)")
    
    def get_current_weights(self) -> Tuple[float, float]:
        """Get current CE and Dice weights based on phase"""
        if self.current_phase == "phase1":
            return 1.0, 0.0
        
        elif self.current_phase == "transition":
            # Gradual transition
            epochs_in_transition = self.current_epoch - self.transition_start_epoch
            progress = min(epochs_in_transition / self.transition_epochs, 1.0)
            
            # Smooth transition using cosine annealing
            import math
            progress = 0.5 * (1 - math.cos(math.pi * progress))
            
            dice_weight = self.final_dice_weight * progress
            ce_weight = 1.0 - dice_weight
            return ce_weight, dice_weight
        
        else:  # phase2
            return 1.0 - self.final_dice_weight, self.final_dice_weight
    
    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            input: Predicted logits (B, C, H, W)
            target: Ground truth labels (B, H, W)
            
        Returns:
            Combined loss value
        """
        ce_weight, dice_weight = self.get_current_weights()
        
        # Calculate CE loss (always active)
        ce_loss = self.ce_loss(input, target)
        
        # Calculate Dice loss if needed
        if dice_weight > 0:
            dice_loss = self.dice_loss(input, target)
            total_loss = ce_weight * ce_loss + dice_weight * dice_loss
        else:
            total_loss = ce_loss
        
        return total_loss
    
    def get_phase_info(self) -> Dict[str, any]:
        """Get current phase information"""
        ce_weight, dice_weight = self.get_current_weights()
        return {
            'phase': self.current_phase,
            'epoch': self.current_epoch,
            'ce_weight': ce_weight,
            'dice_weight': dice_weight,
            'phase1_converged': self.phase1_converged,
            'patience_counter': self.patience_counter
        }


class TverskyLoss(nn.Module):
    """
    Tversky loss - generalization of Dice loss with adjustable FP/FN penalties
    """
    
    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        smooth: float = 1e-6,
        reduction: str = 'mean'
    ):
        """
        Args:
            alpha: Weight for false positives
            beta: Weight for false negatives
            smooth: Smoothing factor
            reduction: Reduction method
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.reduction = reduction
    
    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            input: Predicted logits (B, C, H, W)
            target: Ground truth labels (B, H, W)
            
        Returns:
            Tversky loss value
        """
        num_classes = input.shape[1]
        
        # Apply softmax
        input = F.softmax(input, dim=1)
        
        # One-hot encode target
        target_one_hot = F.one_hot(target, num_classes=num_classes)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()
        
        # Calculate Tversky index for each class
        tversky_scores = []
        for i in range(num_classes):
            input_i = input[:, i, :, :].contiguous().view(-1)
            target_i = target_one_hot[:, i, :, :].contiguous().view(-1)
            
            true_pos = (input_i * target_i).sum()
            false_pos = (input_i * (1 - target_i)).sum()
            false_neg = ((1 - input_i) * target_i).sum()
            
            tversky = (true_pos + self.smooth) / (
                true_pos + self.alpha * false_pos + self.beta * false_neg + self.smooth
            )
            tversky_scores.append(1 - tversky)  # Convert to loss
        
        # Aggregate losses
        tversky_loss = torch.stack(tversky_scores)
        
        if self.reduction == 'mean':
            return tversky_loss.mean()
        elif self.reduction == 'sum':
            return tversky_loss.sum()
        else:
            return tversky_loss


def get_loss_function(
    loss_name: str,
    weight: Optional[torch.Tensor] = None,
    **kwargs
) -> nn.Module:
    """
    Get loss function by name
    
    Args:
        loss_name: Name of the loss function
        weight: Class weights (optional)
        **kwargs: Additional loss-specific arguments
        
    Returns:
        Loss function instance
    """
    loss_functions = {
        'ce': WeightedCrossEntropyLoss,
        'cross_entropy': WeightedCrossEntropyLoss,
        'dice': DiceLoss,
        'focal': FocalLoss,
        'tversky': TverskyLoss,
        'dice_ce': DiceCELoss,
        'ce_dice': DiceCELoss,  # Alias
        'dynamic_dice_ce': DiceCELoss,  # Will be configured with dynamic weighting
        'adaptive': AdaptivePhaseLoss  # New adaptive phase-based loss
    }
    
    loss_name = loss_name.lower()
    if loss_name not in loss_functions:
        raise ValueError(f"Unknown loss: {loss_name}. "
                        f"Available: {list(loss_functions.keys())}")
    
    loss_class = loss_functions[loss_name]
    
    # Add weight parameter if applicable
    if weight is not None:
        if loss_name in ['ce', 'cross_entropy']:
            kwargs['weight'] = weight
        elif loss_name == 'focal':
            kwargs['alpha'] = weight
        elif loss_name in ['dice_ce', 'ce_dice', 'dynamic_dice_ce']:
            # For combined loss, only CE component uses weights
            kwargs['class_weights'] = weight
        elif loss_name == 'adaptive':
            # Adaptive phase loss uses weights for CE component
            kwargs['class_weights'] = weight
        # Note: Pure Dice loss no longer uses weights (following standard practice)
    
    # Configure dynamic weighting for dynamic_dice_ce
    if loss_name == 'dynamic_dice_ce':
        kwargs['dynamic_weighting'] = True
        kwargs['dice_delay_epochs'] = kwargs.get('dice_delay_epochs', 20)
        kwargs['dice_weight'] = kwargs.get('dice_weight', 0.5)
        kwargs['ce_weight'] = kwargs.get('ce_weight', 0.5)
    
    return loss_class(**kwargs)