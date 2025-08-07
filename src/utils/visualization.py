import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import torch
from typing import Optional, Dict, List, Tuple
import json
from pathlib import Path


def load_color_map():
    """Load color mapping for anatomical structures"""
    # Load categories
    categories_file = Path(__file__).parent.parent.parent / 'categories.json'
    with open(categories_file, 'r') as f:
        categories = json.load(f)['categories']
    
    label_map = {0: 'Background'}
    label_colors = {0: [0, 0, 0]}  # Background is black
    
    # Define specific colors for each structure
    structure_colors = {
        1: [255, 0, 0],      # SR - Red
        2: [0, 255, 0],      # LR - Green
        3: [0, 0, 255],      # MR - Blue
        4: [255, 255, 0],    # IR - Yellow
        5: [255, 0, 255],    # ON - Magenta
        6: [0, 255, 255],    # FAT - Cyan
        7: [255, 128, 0],    # LG - Orange
        8: [128, 0, 255],    # SO - Purple
        9: [128, 128, 128]   # EB - Gray
    }
    
    for cat in categories:
        label_map[cat['id']] = cat['name']
        label_colors[cat['id']] = [c/255 for c in structure_colors[cat['id']]]
    
    # Create custom colormap
    colors = []
    for i in range(10):  # 0-9 labels
        if i in label_colors:
            colors.append(label_colors[i])
        else:
            colors.append([0, 0, 0])
    
    custom_cmap = ListedColormap(colors)
    
    return label_map, label_colors, custom_cmap


def visualize_sample(
    image: np.ndarray,
    mask: np.ndarray,
    pred: Optional[np.ndarray] = None,
    title: str = "Sample",
    figsize: Tuple[int, int] = (15, 5)
) -> plt.Figure:
    """
    Visualize a single sample with image, ground truth, and optional prediction.
    
    Args:
        image: Input image (H, W) or (C, H, W)
        mask: Ground truth mask (H, W)
        pred: Predicted mask (H, W)
        title: Figure title
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    label_map, label_colors, custom_cmap = load_color_map()
    
    # Handle tensor inputs
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    if pred is not None and isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    
    # Handle channel dimension
    if len(image.shape) == 3:
        if image.shape[0] == 1:
            image = image[0]
        elif image.shape[0] == 3:
            image = np.transpose(image, (1, 2, 0))
    
    # Create figure
    n_cols = 3 if pred is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=figsize)
    
    # Plot image
    axes[0].imshow(image, cmap='gray' if len(image.shape) == 2 else None)
    axes[0].set_title('Input Image')
    axes[0].axis('off')
    
    # Plot ground truth
    im1 = axes[1].imshow(mask, cmap=custom_cmap, vmin=0, vmax=9)
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    
    # Plot prediction if provided
    if pred is not None:
        im2 = axes[2].imshow(pred, cmap=custom_cmap, vmin=0, vmax=9)
        axes[2].set_title('Prediction')
        axes[2].axis('off')
    
    # Add colorbar legend
    if n_cols == 3:
        fig.subplots_adjust(right=0.85)
        legend_ax = fig.add_axes([0.87, 0.15, 0.12, 0.7])
    else:
        fig.subplots_adjust(right=0.85)
        legend_ax = fig.add_axes([0.87, 0.15, 0.12, 0.7])
    
    legend_ax.axis('off')
    
    # Create legend
    legend_elements = []
    for label_id, name in label_map.items():
        if label_id > 0:  # Skip background
            color = label_colors[label_id]
            rect = plt.Rectangle((0, 0), 1, 1, fc=color)
            legend_elements.append((rect, f'{label_id}: {name}'))
    
    for i, (rect, text) in enumerate(legend_elements):
        legend_ax.add_patch(plt.Rectangle((0, 0.9 - i*0.1), 0.15, 0.08, 
                                          fc=rect.get_facecolor()))
        legend_ax.text(0.2, 0.94 - i*0.1, text, va='center', fontsize=10)
    
    legend_ax.set_xlim(0, 1)
    legend_ax.set_ylim(0, 1)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig


def visualize_batch(
    images: torch.Tensor,
    masks: torch.Tensor,
    preds: Optional[torch.Tensor] = None,
    max_samples: int = 4,
    figsize: Tuple[int, int] = (15, 12)
) -> plt.Figure:
    """
    Visualize a batch of samples.
    
    Args:
        images: Batch of images (B, C, H, W)
        masks: Batch of masks (B, H, W)
        preds: Batch of predictions (B, H, W) or (B, C, H, W)
        max_samples: Maximum number of samples to display
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    label_map, label_colors, custom_cmap = load_color_map()
    
    batch_size = min(images.shape[0], max_samples)
    n_cols = 3 if preds is not None else 2
    
    fig, axes = plt.subplots(batch_size, n_cols, figsize=figsize)
    
    if batch_size == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(batch_size):
        # Get single sample
        img = images[i].cpu().numpy()
        mask = masks[i].cpu().numpy()
        
        # Handle channel dimension for image
        if img.shape[0] == 1:
            img = img[0]
        elif img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        
        # Plot image
        axes[i, 0].imshow(img, cmap='gray' if len(img.shape) == 2 else None)
        axes[i, 0].set_title(f'Image {i+1}')
        axes[i, 0].axis('off')
        
        # Plot ground truth
        axes[i, 1].imshow(mask, cmap=custom_cmap, vmin=0, vmax=9)
        axes[i, 1].set_title(f'GT {i+1}')
        axes[i, 1].axis('off')
        
        # Plot prediction if provided
        if preds is not None:
            pred = preds[i]
            if isinstance(pred, torch.Tensor):
                # If pred has class dimension, take argmax
                if len(pred.shape) == 3:
                    pred = torch.argmax(pred, dim=0)
                pred = pred.cpu().numpy()
            
            axes[i, 2].imshow(pred, cmap=custom_cmap, vmin=0, vmax=9)
            axes[i, 2].set_title(f'Pred {i+1}')
            axes[i, 2].axis('off')
    
    plt.suptitle('Batch Visualization', fontsize=14)
    plt.tight_layout()
    
    return fig


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 10)
) -> plt.Figure:
    """
    Plot training history with loss and metrics.
    
    Args:
        history: Dictionary with training history
        save_path: Path to save the figure
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Plot training loss
    if 'train_loss' in history:
        axes[0, 0].plot(history['train_loss'], label='Train Loss')
    if 'val_loss' in history:
        axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Loss History')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot Dice score
    if 'train_dice' in history:
        axes[0, 1].plot(history['train_dice'], label='Train Dice')
    if 'val_dice' in history:
        axes[0, 1].plot(history['val_dice'], label='Val Dice')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Dice Score')
    axes[0, 1].set_title('Dice Score History')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot IoU
    if 'train_iou' in history:
        axes[1, 0].plot(history['train_iou'], label='Train IoU')
    if 'val_iou' in history:
        axes[1, 0].plot(history['val_iou'], label='Val IoU')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('IoU')
    axes[1, 0].set_title('IoU History')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot learning rate
    if 'learning_rate' in history:
        axes[1, 1].plot(history['learning_rate'])
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_yscale('log')
    
    plt.suptitle('Training History', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    
    return fig


def plot_class_metrics(
    class_metrics: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8)
) -> plt.Figure:
    """
    Plot per-class metrics as bar chart.
    
    Args:
        class_metrics: Dictionary with class names and their metrics
        save_path: Path to save the figure
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    label_map, _, _ = load_color_map()
    
    # Prepare data
    classes = list(class_metrics.keys())
    metrics = list(class_metrics[classes[0]].keys())
    
    n_classes = len(classes)
    n_metrics = len(metrics)
    
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    
    if n_metrics == 1:
        axes = [axes]
    
    x = np.arange(n_classes)
    width = 0.8
    
    for i, metric in enumerate(metrics):
        values = [class_metrics[cls][metric] for cls in classes]
        colors = ['gray' if cls == 'Background' else 'steelblue' for cls in classes]
        
        axes[i].bar(x, values, width, color=colors)
        axes[i].set_xlabel('Class')
        axes[i].set_ylabel(metric)
        axes[i].set_title(f'{metric} by Class')
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(classes, rotation=45, ha='right')
        axes[i].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for j, v in enumerate(values):
            axes[i].text(j, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    plt.suptitle('Per-Class Metrics', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    
    return fig