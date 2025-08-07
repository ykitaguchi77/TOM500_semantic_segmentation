"""
Evaluation script for trained segmentation models
"""

import os
import sys
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data.dataset import OrbitalMRIDataset
from src.data.transforms import get_validation_augmentation, get_tta_augmentation
from src.models.model_factory import create_model
from src.evaluation.metrics import SegmentationMetrics, calculate_hausdorff_distance, calculate_volume_similarity
from src.utils.visualization import visualize_batch, plot_class_metrics


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Evaluate segmentation model')
    
    # Model arguments
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--model', type=str, required=True,
                       choices=['unet', 'unet++', 'attention_unet', 
                               'deeplabv3', 'deeplabv3+', 'hrnet'],
                       help='Model architecture')
    parser.add_argument('--encoder', type=str, default='resnet34',
                       help='Encoder backbone (for U-Net/DeepLab models)')
    
    # Data arguments
    parser.add_argument('--data-dir', type=str, default='TOM500',
                       help='Path to TOM500 dataset')
    parser.add_argument('--split', type=str, default='val',
                       choices=['train', 'val'],
                       help='Dataset split to evaluate')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for evaluation')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--image-size', type=int, default=256,
                       help='Input image size')
    
    # Evaluation arguments
    parser.add_argument('--use-tta', action='store_true',
                       help='Use test time augmentation')
    parser.add_argument('--save-predictions', action='store_true',
                       help='Save prediction visualizations')
    parser.add_argument('--num-visualize', type=int, default=10,
                       help='Number of samples to visualize')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--output-dir', type=str, default='evaluation_results',
                       help='Directory to save results')
    
    return parser.parse_args()


def load_model(checkpoint_path, model_name, encoder_name, device):
    """Load model from checkpoint"""
    
    # Create model
    if model_name == 'hrnet':
        model = create_model(
            model_name=model_name,
            in_channels=1,
            classes=10,
            width=32
        )
    else:
        model = create_model(
            model_name=model_name,
            in_channels=1,
            classes=10,
            encoder_name=encoder_name,
            encoder_weights=None  # Don't load pretrained weights
        )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"Checkpoint best dice: {checkpoint.get('best_val_dice', 'N/A'):.4f}")
    
    return model


def evaluate_model(model, data_loader, device, use_tta=False):
    """Evaluate model on dataset"""
    
    # Initialize metrics
    metrics = SegmentationMetrics(
        num_classes=10,
        class_names=['Background', 'SR', 'LR', 'MR', 'IR', 'ON', 'FAT', 'LG', 'SO', 'EB']
    )
    
    # Get TTA transforms if needed
    tta_transforms = get_tta_augmentation() if use_tta else [None]
    
    # Evaluation loop
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Evaluating'):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            if use_tta:
                # Test time augmentation
                batch_preds = []
                for transform in tta_transforms:
                    if transform is not None:
                        # Apply transform
                        augmented = transform(image=images.cpu().numpy().transpose(0, 2, 3, 1)[0])
                        aug_image = torch.from_numpy(augmented['image'].transpose(2, 0, 1)).unsqueeze(0).to(device)
                        pred = model(aug_image)
                        # Reverse transform
                        # Note: This is simplified, proper TTA needs inverse transforms
                        batch_preds.append(pred)
                    else:
                        batch_preds.append(model(images))
                
                # Average predictions
                predictions = torch.stack(batch_preds).mean(dim=0)
            else:
                predictions = model(images)
            
            # Update metrics
            metrics.update(predictions, masks)
            
            # Store for additional analysis
            pred_labels = torch.argmax(predictions, dim=1)
            all_predictions.append(pred_labels.cpu())
            all_targets.append(masks.cpu())
    
    # Get all metrics
    results = metrics.get_all_metrics(per_class=True)
    
    # Calculate additional metrics for a subset
    print("\nCalculating additional metrics (subset)...")
    hd_scores = []
    vs_scores = []
    
    num_samples = min(20, len(all_predictions))
    for i in range(num_samples):
        pred = all_predictions[i][0].numpy()  # First sample in batch
        target = all_targets[i][0].numpy()
        
        # Calculate for non-background classes
        for class_idx in range(1, 10):
            pred_mask = (pred == class_idx).astype(np.float32)
            target_mask = (target == class_idx).astype(np.float32)
            
            if target_mask.sum() > 0:  # Only if class exists in target
                hd = calculate_hausdorff_distance(pred_mask, target_mask, percentile=95)
                vs = calculate_volume_similarity(pred_mask, target_mask)
                
                if not np.isinf(hd):
                    hd_scores.append(hd)
                vs_scores.append(vs)
    
    if hd_scores:
        results['mean_hausdorff_95'] = np.mean(hd_scores)
        results['std_hausdorff_95'] = np.std(hd_scores)
    
    if vs_scores:
        results['mean_volume_similarity'] = np.mean(vs_scores)
        results['std_volume_similarity'] = np.std(vs_scores)
    
    return results, metrics, all_predictions, all_targets


def save_visualizations(model, data_loader, device, output_dir, num_samples=10):
    """Save prediction visualizations"""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    saved = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            if saved >= num_samples:
                break
            
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            predictions = model(images)
            pred_labels = torch.argmax(predictions, dim=1)
            
            # Visualize batch
            fig = visualize_batch(
                images=images,
                masks=masks,
                preds=pred_labels,
                max_samples=min(4, images.shape[0])
            )
            
            # Save figure
            fig.savefig(output_dir / f'batch_{batch_idx}.png', dpi=100, bbox_inches='tight')
            plt.close(fig)
            
            saved += images.shape[0]
            print(f"Saved visualization for batch {batch_idx}")


def main():
    """Main evaluation function"""
    
    # Parse arguments
    args = parse_args()
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model = load_model(
        args.checkpoint,
        args.model,
        args.encoder,
        args.device
    )
    
    # Create data loader
    print(f"\nLoading {args.split} dataset...")
    
    transform = get_validation_augmentation(
        target_size=(args.image_size, args.image_size)
    )
    
    dataset = OrbitalMRIDataset(
        data_dir=args.data_dir,
        split=args.split,
        transform=transform,
        target_size=(args.image_size, args.image_size),
        normalize=True,
        cache_data=False
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if args.device == 'cuda' else False
    )
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Number of batches: {len(data_loader)}")
    
    # Evaluate model
    print("\n" + "="*60)
    print("EVALUATING MODEL")
    print("="*60)
    
    results, metrics, predictions, targets = evaluate_model(
        model,
        data_loader,
        args.device,
        use_tta=args.use_tta
    )
    
    # Print metrics
    metrics.print_metrics(per_class=True)
    
    # Add model metadata to results
    results['model_info'] = {
        'model_name': args.model,
        'encoder': args.encoder,
        'checkpoint': args.checkpoint,
        'image_size': args.image_size,
        'use_tta': args.use_tta,
        'num_parameters': sum(p.numel() for p in model.parameters()),
        'evaluation_date': str(Path(args.checkpoint).stat().st_mtime if Path(args.checkpoint).exists() else 'Unknown'),
        'dataset_split': args.split
    }
    
    # Save results with model-specific filename
    model_suffix = f"{args.model}_{args.encoder}" if args.encoder != 'none' else args.model
    results_file = output_dir / f'evaluation_results_{model_suffix}.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to: {results_file}")
    
    # Plot class metrics
    class_metrics = {
        name: {
            'Dice': results.get(f'dice_{name}', 0),
            'IoU': results.get(f'iou_{name}', 0),
            'Precision': results.get(f'precision_{name}', 0),
            'Recall': results.get(f'recall_{name}', 0)
        }
        for name in ['Background', 'SR', 'LR', 'MR', 'IR', 'ON', 'FAT', 'LG', 'SO', 'EB']
    }
    
    model_suffix = f"{args.model}_{args.encoder}" if args.encoder != 'none' else args.model
    fig = plot_class_metrics(class_metrics, save_path=str(output_dir / f'class_metrics_{model_suffix}.png'))
    plt.close(fig)
    
    # Save visualizations
    if args.save_predictions:
        print(f"\nSaving {args.num_visualize} prediction visualizations...")
        save_visualizations(
            model,
            data_loader,
            args.device,
            output_dir / 'visualizations',
            num_samples=args.num_visualize
        )
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Dataset: {args.split}")
    print(f"Mean Dice: {results['mean_dice']:.4f}")
    print(f"Mean Dice (no BG): {results['mean_dice_no_bg']:.4f}")
    print(f"Mean IoU: {results['mean_iou']:.4f}")
    print(f"Mean IoU (no BG): {results['mean_iou_no_bg']:.4f}")
    
    if 'mean_hausdorff_95' in results:
        print(f"Mean HD95: {results['mean_hausdorff_95']:.2f} ± {results['std_hausdorff_95']:.2f}")
    
    if 'mean_volume_similarity' in results:
        print(f"Mean Volume Similarity: {results['mean_volume_similarity']:.4f} ± {results['std_volume_similarity']:.4f}")
    
    print("\nEvaluation completed!")
    
    return 0


if __name__ == "__main__":
    exit(main())