"""
Training utilities and trainer class for semantic segmentation
"""

import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from typing import Dict, Optional, Tuple, Any
from pathlib import Path
import numpy as np

from ..evaluation.metrics import SegmentationMetrics
from ..utils.visualization import visualize_batch


class Trainer:
    """
    Trainer class for semantic segmentation models
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: Optional[Any] = None,
        device: str = 'cuda',
        num_classes: int = 10,
        class_names: Optional[list] = None,
        checkpoint_dir: str = 'checkpoints',
        log_dir: str = 'logs',
        use_amp: bool = True,
        gradient_clip: Optional[float] = None
    ):
        """
        Args:
            model: Segmentation model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to use ('cuda' or 'cpu')
            num_classes: Number of classes
            class_names: Names of classes
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory to save logs
            use_amp: Whether to use automatic mixed precision
            gradient_clip: Gradient clipping value
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.num_classes = num_classes
        self.class_names = class_names
        self.use_amp = use_amp and device == 'cuda'
        self.gradient_clip = gradient_clip
        
        # Setup directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir = Path(log_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize metrics
        self.train_metrics = SegmentationMetrics(num_classes, class_names)
        self.val_metrics = SegmentationMetrics(num_classes, class_names)
        
        # Initialize AMP
        if self.use_amp:
            from torch.amp import GradScaler
            self.scaler = GradScaler('cuda')
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_dice': [],
            'val_dice': [],
            'train_iou': [],
            'val_iou': [],
            'learning_rate': []
        }
        
        self.best_val_dice = 0
        self.best_phase1_dice = 0
        self.best_phase2_dice = 0
        self.current_phase = "phase1"
        self.current_epoch = 0
        self.batch_idx = 0  # Track batch index for OneCycleLR
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch
        
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        self.train_metrics.reset()
        
        total_loss = 0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc=f'Train Epoch {self.current_epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with AMP
            if self.use_amp:
                with autocast(device_type='cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
            
            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.gradient_clip:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                
                # Gradient clipping
                if self.gradient_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                
                self.optimizer.step()
            
            # Update OneCycleLR scheduler per batch (AFTER optimizer.step())
            # Note: OneCycleLR needs to be called after each batch
            if self.scheduler is not None and isinstance(self.scheduler, torch.optim.lr_scheduler.OneCycleLR):
                self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            self.train_metrics.update(outputs, masks)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.4f}'
            })
        
        # Calculate epoch metrics
        avg_loss = total_loss / num_batches
        metrics = self.train_metrics.get_all_metrics()
        
        return {
            'loss': avg_loss,
            'dice': metrics['mean_dice'],
            'iou': metrics['mean_iou'],
            'accuracy': metrics['overall_accuracy']
        }
    
    def validate_epoch(self) -> Dict[str, float]:
        """
        Validate for one epoch
        
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        self.val_metrics.reset()
        
        total_loss = 0
        num_batches = len(self.val_loader)
        
        pbar = tqdm(self.val_loader, desc=f'Val Epoch {self.current_epoch}')
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(pbar):
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                # Forward pass
                if self.use_amp:
                    with autocast(device_type='cuda'):
                        outputs = self.model(images)
                        loss = self.criterion(outputs, masks)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                
                # Update metrics
                total_loss += loss.item()
                self.val_metrics.update(outputs, masks)
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{total_loss / (batch_idx + 1):.4f}'
                })
        
        # Calculate epoch metrics
        avg_loss = total_loss / num_batches
        metrics = self.val_metrics.get_all_metrics(per_class=True)
        
        return {
            'loss': avg_loss,
            'dice': metrics['mean_dice'],
            'iou': metrics['mean_iou'],
            'accuracy': metrics['overall_accuracy'],
            'all_metrics': metrics
        }
    
    def train(
        self,
        num_epochs: int,
        save_every: int = 5,
        validate_every: int = 1,
        patience: int = 20
    ) -> Dict[str, list]:
        """
        Train the model
        
        Args:
            num_epochs: Number of epochs to train
            save_every: Save checkpoint every N epochs
            validate_every: Validate every N epochs
            patience: Early stopping patience
            
        Returns:
            Training history
        """
        import platform
        from datetime import datetime
        
        self.training_start_time = datetime.now().isoformat()
        
        print(f"\n{'='*60}")
        print(f"Starting training for {num_epochs} epochs")
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.use_amp}")
        print(f"Python: {platform.python_version()}")
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")
        print(f"{'='*60}\n")
        
        patience_counter = 0
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch + 1
            epoch_start = time.time()
            
            # Update loss function epoch if using dynamic/adaptive weighting
            if hasattr(self.criterion, 'set_epoch'):
                self.criterion.set_epoch(self.current_epoch)
            
            # Update phase for adaptive loss
            if hasattr(self.criterion, 'update_phase') and epoch % validate_every == 0 and epoch > 0:
                # Get previous validation metrics for phase detection
                if len(self.history['val_loss']) > 0:
                    self.criterion.update_phase(
                        self.history['val_loss'][-1],
                        self.history['val_dice'][-1]
                    )
                    # Update current phase
                    if hasattr(self.criterion, 'get_phase_info'):
                        phase_info = self.criterion.get_phase_info()
                        self.current_phase = phase_info['phase']
                        
                        # Reset patience counter when entering phase2
                        if self.current_phase == "transition" and phase_info.get('phase1_converged'):
                            patience_counter = 0
                            print(f"Resetting patience counter for Phase 2")
                            
                            # Adjust learning rate for phase 2
                            if self.scheduler is not None and hasattr(self.scheduler, 'base_lrs'):
                                # Reduce learning rate for fine-tuning
                                for param_group in self.optimizer.param_groups:
                                    param_group['lr'] = param_group['lr'] * 0.1
                                print(f"Reduced learning rate to {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Training
            train_metrics = self.train_epoch()
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_dice'].append(train_metrics['dice'])
            self.history['train_iou'].append(train_metrics['iou'])
            
            # Validation
            if epoch % validate_every == 0:
                val_metrics = self.validate_epoch()
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_dice'].append(val_metrics['dice'])
                self.history['val_iou'].append(val_metrics['iou'])
                
                # Print metrics
                self.print_epoch_summary(train_metrics, val_metrics, time.time() - epoch_start)
                
                # Check for improvement based on current phase
                improved = False
                
                # Phase-specific best model tracking
                if self.current_phase in ["phase1", "transition"] and not hasattr(self.criterion, 'phase1_converged'):
                    # Phase 1: Track best CE-only model
                    if val_metrics['dice'] > self.best_phase1_dice:
                        self.best_phase1_dice = val_metrics['dice']
                        self.save_checkpoint(f'best_phase1_{self.model.__class__.__name__.lower()}_model.pth', val_metrics)
                        print(f"  ✓ New best Phase 1 model saved (Dice: {self.best_phase1_dice:.4f})")
                        improved = True
                else:
                    # Phase 2: Track best CE+Dice model
                    if val_metrics['dice'] > self.best_phase2_dice:
                        self.best_phase2_dice = val_metrics['dice']
                        self.save_checkpoint(f'best_phase2_{self.model.__class__.__name__.lower()}_model.pth', val_metrics)
                        print(f"  ✓ New best Phase 2 model saved (Dice: {self.best_phase2_dice:.4f})")
                        improved = True
                
                # Overall best model tracking
                if val_metrics['dice'] > self.best_val_dice:
                    self.best_val_dice = val_metrics['dice']
                    self.save_checkpoint(f'best_{self.model.__class__.__name__.lower()}_model.pth', val_metrics)
                    print(f"  ✓ New overall best model saved (Dice: {self.best_val_dice:.4f})")
                    improved = True
                
                # Update patience counter
                if improved:
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                # Early stopping
                if patience_counter >= patience:
                    print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                    break
            
            # Learning rate scheduling
            if self.scheduler is not None:
                if hasattr(self.scheduler, 'get_last_lr'):
                    self.history['learning_rate'].append(self.scheduler.get_last_lr()[0])
                
                # Different update strategies for different schedulers
                if isinstance(self.scheduler, torch.optim.lr_scheduler.OneCycleLR):
                    # OneCycleLR is updated per batch in train_epoch
                    pass
                elif isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    # ReduceLROnPlateau needs the metric
                    self.scheduler.step(val_metrics['dice'])
                else:
                    # Other schedulers are updated per epoch
                    self.scheduler.step()
            
            # Save checkpoint
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch + 1}.pth', train_metrics)
        
        # Save final model
        self.save_checkpoint('final_model.pth', train_metrics)
        
        # Save training history
        self.save_history()
        
        print(f"\n{'='*60}")
        print(f"Training completed!")
        print(f"Best validation Dice: {self.best_val_dice:.4f}")
        print(f"{'='*60}\n")
        
        return self.history
    
    def save_checkpoint(
        self,
        filename: str,
        metrics: Dict[str, float]
    ):
        """
        Save model checkpoint
        
        Args:
            filename: Checkpoint filename
            metrics: Current metrics to save
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'best_val_dice': self.best_val_dice,
            'history': self.history,
            # Model metadata for easy identification
            'model_name': self.model.__class__.__name__,
            'num_parameters': sum(p.numel() for p in self.model.parameters()),
            'device': str(self.device),
            'mixed_precision': self.use_amp,
            # Training hyperparameters for reproducibility
            'hyperparameters': {
                'optimizer': self.optimizer.__class__.__name__,
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                'weight_decay': self.optimizer.param_groups[0].get('weight_decay', 0),
                'scheduler': self.scheduler.__class__.__name__ if self.scheduler else None,
                'gradient_clip': self.gradient_clip,
                'num_classes': self.num_classes,
                'checkpoint_dir': str(self.checkpoint_dir),
                'training_start': getattr(self, 'training_start_time', None)
            }
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if self.use_amp:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(checkpoint, self.checkpoint_dir / filename)
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_dice = checkpoint.get('best_val_dice', 0)
        self.history = checkpoint.get('history', self.history)
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.use_amp and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        print(f"Checkpoint loaded from {checkpoint_path}")
        print(f"Resuming from epoch {self.current_epoch}")
    
    def save_history(self):
        """Save training history to JSON"""
        history_path = self.log_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=4)
    
    def print_epoch_summary(
        self,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        epoch_time: float
    ):
        """
        Print epoch summary
        
        Args:
            train_metrics: Training metrics
            val_metrics: Validation metrics
            epoch_time: Time taken for epoch
        """
        print(f"\nEpoch {self.current_epoch} Summary:")
        print(f"  Time: {epoch_time:.2f}s")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
              f"Dice: {train_metrics['dice']:.4f}, "
              f"IoU: {train_metrics['iou']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Dice: {val_metrics['dice']:.4f}, "
              f"IoU: {val_metrics['iou']:.4f}")
        
        if self.scheduler is not None and hasattr(self.scheduler, 'get_last_lr'):
            print(f"  LR: {self.scheduler.get_last_lr()[0]:.6f}")