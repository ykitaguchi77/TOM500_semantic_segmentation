"""
Main training script for semantic segmentation models
"""

import os
import sys
import argparse
import yaml
import json
import warnings
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import (
    CosineAnnealingLR, 
    CosineAnnealingWarmRestarts,
    ReduceLROnPlateau, 
    StepLR,
    OneCycleLR,
    ExponentialLR
)

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data.dataset import OrbitalMRIDataset
from src.data.transforms import get_training_augmentation, get_validation_augmentation
from src.models.model_factory import create_model, count_parameters
from src.training.losses import get_loss_function
from src.training.trainer import Trainer


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train segmentation model')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='unet',
                       choices=['unet', 'unet++', 'attention_unet', 
                               'deeplabv3', 'deeplabv3+', 'hrnet'],
                       help='Model architecture to use')
    parser.add_argument('--encoder', type=str, default='resnet34',
                       help='Encoder backbone for U-Net/DeepLab models')
    parser.add_argument('--pretrained', action='store_true',
                       help='Use pretrained encoder weights')
    
    # Data arguments
    parser.add_argument('--data-dir', type=str, default='TOM500',
                       help='Path to TOM500 dataset')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--image-size', type=int, default=256,
                       help='Input image size')
    parser.add_argument('--cache-data', action='store_true',
                       help='Cache all data in memory')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=200,
                       help='Number of training epochs (200 for adaptive loss with early stopping)')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='adamw',
                       choices=['adamw', 'adam', 'sgd', 'rmsprop'],
                       help='Optimizer to use (default: AdamW)')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--loss', type=str, default='adaptive',
                       choices=['ce', 'dice', 'focal', 'tversky', 'dice_ce', 'dynamic_dice_ce', 'adaptive'],
                       help='Loss function (adaptive: auto-switches from CE to CE+Dice based on convergence)')
    parser.add_argument('--use-class-weights', action='store_true',
                       help='Use class weights for imbalanced data')
    
    # Scheduler arguments
    parser.add_argument('--scheduler', type=str, default='onecycle',
                       choices=['onecycle', 'cosine', 'cosine_warm', 'step', 'plateau', 'exponential', 'none'],
                       help='Learning rate scheduler (onecycle recommended for faster convergence)')
    parser.add_argument('--patience', type=int, default=20,
                       help='Early stopping patience')
    
    # Augmentation arguments
    parser.add_argument('--no-augmentation', action='store_true',
                       help='Disable data augmentation')
    parser.add_argument('--rotation-limit', type=int, default=15,
                       help='Maximum rotation angle for augmentation')
    
    # Other arguments
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--use-amp', action='store_true',
                       help='Use automatic mixed precision')
    parser.add_argument('--gradient-clip', type=float, default=1.0,
                       help='Gradient clipping value')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--log-dir', type=str, default='logs',
                       help='Directory to save logs')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config file (overrides other arguments)')
    
    return parser.parse_args()


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed):
    """Set random seed for reproducibility"""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_data_loaders(args):
    """Create data loaders"""
    
    # Get augmentation pipelines
    if args.no_augmentation:
        train_transform = None
        val_transform = None
    else:
        train_transform = get_training_augmentation(
            target_size=(args.image_size, args.image_size),
            rotation_limit=args.rotation_limit,
            use_elastic=True,
            use_random_crop=True
        )
        val_transform = get_validation_augmentation(
            target_size=(args.image_size, args.image_size)
        )
    
    # Create datasets
    train_dataset = OrbitalMRIDataset(
        data_dir=args.data_dir,
        split='train',
        transform=train_transform,
        target_size=(args.image_size, args.image_size),
        normalize=True,
        cache_data=args.cache_data
    )
    
    val_dataset = OrbitalMRIDataset(
        data_dir=args.data_dir,
        split='val',
        transform=val_transform,
        target_size=(args.image_size, args.image_size),
        normalize=True,
        cache_data=args.cache_data
    )
    
    # Get class weights if needed
    class_weights = None
    if args.use_class_weights:
        print("\nCalculating class weights...")
        class_weights = train_dataset.get_class_weights(sample_size=100)
        
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if args.device == 'cuda' else False,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if args.device == 'cuda' else False
    )
    
    return train_loader, val_loader, class_weights


def get_model(args):
    """Create model"""
    
    # Set encoder weights
    encoder_weights = 'imagenet' if args.pretrained else None
    
    # Create model
    if args.model == 'hrnet':
        # HRNet doesn't use encoder
        model = create_model(
            model_name=args.model,
            in_channels=1,
            classes=10,
            width=32  # or 48 for larger model
        )
    else:
        # U-Net and DeepLab models
        model = create_model(
            model_name=args.model,
            in_channels=1,
            classes=10,
            encoder_name=args.encoder,
            encoder_weights=encoder_weights
        )
    
    # Print model info
    params = count_parameters(model)
    print(f"\nModel: {args.model}")
    print(f"Encoder: {args.encoder if args.model != 'hrnet' else 'N/A'}")
    print(f"Parameters: {params['total']:,}")
    print(f"Model size: {params['total_mb']:.2f} MB")
    
    return model


def get_optimizer(model, args):
    """Create optimizer"""
    
    # Get parameters
    if hasattr(model, 'get_params_groups'):
        param_groups = model.get_params_groups()
        # Adjust learning rates based on multipliers
        for group in param_groups:
            group['lr'] = args.lr * group.pop('lr_mult', 1.0)
        params = param_groups
    else:
        params = model.parameters()
    
    # Create optimizer based on choice
    if args.optimizer == 'adamw':
        optimizer = optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == 'adam':
        optimizer = optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == 'sgd':
        optimizer = optim.SGD(params, lr=args.lr, weight_decay=args.weight_decay, momentum=0.9)
    elif args.optimizer == 'rmsprop':
        optimizer = optim.RMSprop(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")
    
    return optimizer


def get_scheduler(optimizer, args, steps_per_epoch):
    """Create learning rate scheduler with improved configurations"""
    
    if args.scheduler == 'none':
        return None
    
    elif args.scheduler == 'onecycle':
        # OneCycleLR - Very effective for faster convergence
        # Automatically handles warmup and cosine annealing
        scheduler = OneCycleLR(
            optimizer,
            max_lr=args.lr * 10,  # Peak learning rate
            epochs=args.epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.3,  # 30% of training for warmup
            anneal_strategy='cos',
            div_factor=10,  # Initial lr = max_lr / div_factor
            final_div_factor=1000,  # Final lr = initial_lr / final_div_factor
        )
    
    elif args.scheduler == 'cosine':
        # Standard cosine annealing (per epoch, not per step)
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,  # Changed from epochs * steps_per_epoch
            eta_min=args.lr * 0.001  # Lower minimum LR
        )
    
    elif args.scheduler == 'cosine_warm':
        # Cosine annealing with warm restarts
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=10,  # First restart after 10 epochs
            T_mult=2,  # Double the period after each restart
            eta_min=args.lr * 0.001
        )
    
    elif args.scheduler == 'step':
        # Step decay - more aggressive reduction
        scheduler = StepLR(
            optimizer,
            step_size=20,  # Reduced from 30
            gamma=0.5  # More aggressive reduction
        )
    
    elif args.scheduler == 'plateau':
        # ReduceLROnPlateau with more aggressive settings
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max',  # For Dice score
            factor=0.5,
            patience=5,  # Reduced from 10
            min_lr=args.lr * 0.0001,
            verbose=True,
            threshold=0.001,  # Minimum improvement to be considered
            cooldown=2  # Wait 2 epochs before next reduction
        )
    
    elif args.scheduler == 'exponential':
        # Exponential decay
        scheduler = ExponentialLR(
            optimizer,
            gamma=0.95  # Multiply LR by 0.95 every epoch
        )
    
    else:
        return None
    
    return scheduler


def main():
    """Main training function"""
    
    # Suppress OneCycleLR warning (it's expected behavior for first batch)
    warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step()` before `optimizer.step()`")
    warnings.filterwarnings("ignore", category=UserWarning, module="torch.optim.lr_scheduler")
    
    # Parse arguments
    args = parse_args()
    
    # Load config if provided
    if args.config:
        config = load_config(args.config)
        # Update args with config
        for key, value in config.items():
            setattr(args, key, value)
    
    # Set seed
    set_seed(args.seed)
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
        args.use_amp = False
    
    if args.device == 'cuda':
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Create experiment directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_name = f"{args.model}_{args.encoder}_{timestamp}"
    
    checkpoint_dir = Path(args.checkpoint_dir) / experiment_name
    log_dir = Path(args.log_dir) / experiment_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    config_path = log_dir / 'config.json'
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=4)
    
    print(f"\nExperiment: {experiment_name}")
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"Logs: {log_dir}")
    
    # Create data loaders
    print("\nLoading data...")
    train_loader, val_loader, class_weights = get_data_loaders(args)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # Create model
    model = get_model(args)
    
    # Create loss function
    if class_weights is not None and args.device == 'cuda':
        class_weights = class_weights.cuda()
    
    criterion = get_loss_function(
        args.loss,
        weight=class_weights if args.use_class_weights else None
    )
    print(f"\nLoss function: {args.loss}")
    print(f"Using class weights: {args.use_class_weights}")
    
    # Create optimizer
    optimizer = get_optimizer(model, args)
    
    # Create scheduler
    scheduler = get_scheduler(optimizer, args, len(train_loader))
    
    # Load categories for class names
    with open('categories.json', 'r') as f:
        categories = json.load(f)['categories']
    class_names = ['Background'] + [cat['name'] for cat in categories]
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=args.device,
        num_classes=10,
        class_names=class_names,
        checkpoint_dir=str(checkpoint_dir),
        log_dir=str(log_dir),
        use_amp=args.use_amp,
        gradient_clip=args.gradient_clip
    )
    
    # Resume from checkpoint if provided
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train model
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    
    history = trainer.train(
        num_epochs=args.epochs,
        save_every=10,
        validate_every=1,
        patience=args.patience
    )
    
    # Save training history with model metadata
    import platform
    history_with_metadata = {
        'model_info': {
            'model_name': args.model,
            'encoder': args.encoder,
            'pretrained': args.pretrained,
            'num_parameters': sum(p.numel() for p in model.parameters()),
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'loss_function': args.loss,
            'use_class_weights': args.use_class_weights,
            'image_size': args.image_size,
            'epochs_trained': trainer.current_epoch,
            'best_val_dice': trainer.best_val_dice
        },
        'training_config': {
            'optimizer': args.optimizer,
            'weight_decay': args.weight_decay,
            'scheduler': args.scheduler,
            'early_stopping': args.patience > 0,
            'patience': args.patience,
            'gradient_clip': args.gradient_clip,
            'mixed_precision': args.use_amp,
            'num_workers': args.num_workers,
            'seed': args.seed,
            'augmentation': {
                'enabled': not args.no_augmentation,
                'rotation_limit': args.rotation_limit,
                'horizontal_flip': True,
                'elastic_deformation': True,
                'random_resized_crop': True
            }
        },
        'environment': {
            'python_version': platform.python_version(),
            'pytorch_version': torch.__version__,
            'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
            'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'platform': platform.platform()
        },
        'history': history,
        'training_args': vars(args)
    }
    
    # Save history to JSON file with model-specific name
    model_suffix = f"{args.model}_{args.encoder}" if args.encoder and args.encoder != 'none' else args.model
    history_file = log_dir / f'training_history_{model_suffix}.json'
    with open(history_file, 'w') as f:
        json.dump(history_with_metadata, f, indent=4)
    print(f"\nTraining history saved to: {history_file}")
    
    # Print final metrics
    trainer.val_metrics.print_metrics(per_class=True)
    
    print("\nTraining completed!")
    best_model_name = f'best_{model.__class__.__name__.lower()}_model.pth'
    print(f"Best model saved at: {checkpoint_dir / best_model_name}")
    
    return 0


if __name__ == "__main__":
    exit(main())