"""
Evaluation metrics for semantic segmentation
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy.spatial.distance import directed_hausdorff


class SegmentationMetrics:
    """
    Comprehensive metrics for semantic segmentation evaluation
    """
    
    def __init__(
        self,
        num_classes: int,
        class_names: Optional[List[str]] = None,
        ignore_index: int = -100
    ):
        """
        Args:
            num_classes: Number of classes
            class_names: Names of classes
            ignore_index: Index to ignore in metric computation
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.ignore_index = ignore_index
        
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))
        self.total_samples = 0
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ):
        """
        Update metrics with new predictions
        
        Args:
            predictions: Predicted labels (B, H, W) or logits (B, C, H, W)
            targets: Ground truth labels (B, H, W)
        """
        # Convert to numpy
        if isinstance(predictions, torch.Tensor):
            if len(predictions.shape) == 4:  # Logits
                predictions = torch.argmax(predictions, dim=1)
            predictions = predictions.cpu().numpy()
        
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        # Flatten arrays
        predictions = predictions.flatten()
        targets = targets.flatten()
        
        # Remove ignored indices
        if self.ignore_index >= 0:
            mask = targets != self.ignore_index
            predictions = predictions[mask]
            targets = targets[mask]
        
        # Update confusion matrix
        for t, p in zip(targets, predictions):
            if t < self.num_classes and p < self.num_classes:
                self.confusion_matrix[t, p] += 1
        
        self.total_samples += len(targets)
    
    def get_dice_score(self, per_class: bool = False) -> Dict[str, float]:
        """
        Calculate Dice score
        
        Args:
            per_class: Whether to return per-class scores
            
        Returns:
            Dictionary with Dice scores
        """
        dice_scores = []
        
        for i in range(self.num_classes):
            tp = self.confusion_matrix[i, i]
            fp = self.confusion_matrix[:, i].sum() - tp
            fn = self.confusion_matrix[i, :].sum() - tp
            
            dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
            dice_scores.append(dice)
        
        result = {
            'mean_dice': np.mean(dice_scores),
            'mean_dice_no_bg': np.mean(dice_scores[1:]) if len(dice_scores) > 1 else 0
        }
        
        if per_class:
            for i, name in enumerate(self.class_names):
                result[f'dice_{name}'] = dice_scores[i]
        
        return result
    
    def get_iou_score(self, per_class: bool = False) -> Dict[str, float]:
        """
        Calculate IoU (Jaccard Index)
        
        Args:
            per_class: Whether to return per-class scores
            
        Returns:
            Dictionary with IoU scores
        """
        iou_scores = []
        
        for i in range(self.num_classes):
            tp = self.confusion_matrix[i, i]
            fp = self.confusion_matrix[:, i].sum() - tp
            fn = self.confusion_matrix[i, :].sum() - tp
            
            iou = tp / (tp + fp + fn + 1e-8)
            iou_scores.append(iou)
        
        result = {
            'mean_iou': np.mean(iou_scores),
            'mean_iou_no_bg': np.mean(iou_scores[1:]) if len(iou_scores) > 1 else 0
        }
        
        if per_class:
            for i, name in enumerate(self.class_names):
                result[f'iou_{name}'] = iou_scores[i]
        
        return result
    
    def get_accuracy(self) -> Dict[str, float]:
        """
        Calculate accuracy metrics
        
        Returns:
            Dictionary with accuracy metrics
        """
        # Overall accuracy
        correct = np.diag(self.confusion_matrix).sum()
        total = self.confusion_matrix.sum()
        overall_acc = correct / (total + 1e-8)
        
        # Per-class accuracy
        class_acc = []
        for i in range(self.num_classes):
            class_total = self.confusion_matrix[i, :].sum()
            if class_total > 0:
                class_acc.append(self.confusion_matrix[i, i] / class_total)
            else:
                class_acc.append(0)
        
        return {
            'overall_accuracy': overall_acc,
            'mean_class_accuracy': np.mean(class_acc),
            'mean_class_accuracy_no_bg': np.mean(class_acc[1:]) if len(class_acc) > 1 else 0
        }
    
    def get_precision_recall(self, per_class: bool = False) -> Dict[str, float]:
        """
        Calculate precision and recall
        
        Args:
            per_class: Whether to return per-class scores
            
        Returns:
            Dictionary with precision and recall
        """
        precision_scores = []
        recall_scores = []
        f1_scores = []
        
        for i in range(self.num_classes):
            tp = self.confusion_matrix[i, i]
            fp = self.confusion_matrix[:, i].sum() - tp
            fn = self.confusion_matrix[i, :].sum() - tp
            
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
            
            precision_scores.append(precision)
            recall_scores.append(recall)
            f1_scores.append(f1)
        
        result = {
            'mean_precision': np.mean(precision_scores),
            'mean_recall': np.mean(recall_scores),
            'mean_f1': np.mean(f1_scores),
            'mean_precision_no_bg': np.mean(precision_scores[1:]) if len(precision_scores) > 1 else 0,
            'mean_recall_no_bg': np.mean(recall_scores[1:]) if len(recall_scores) > 1 else 0,
            'mean_f1_no_bg': np.mean(f1_scores[1:]) if len(f1_scores) > 1 else 0
        }
        
        if per_class:
            for i, name in enumerate(self.class_names):
                result[f'precision_{name}'] = precision_scores[i]
                result[f'recall_{name}'] = recall_scores[i]
                result[f'f1_{name}'] = f1_scores[i]
        
        return result
    
    def get_all_metrics(self, per_class: bool = False) -> Dict[str, float]:
        """
        Get all metrics
        
        Args:
            per_class: Whether to include per-class metrics
            
        Returns:
            Dictionary with all metrics
        """
        metrics = {}
        
        # Get all metric types
        metrics.update(self.get_dice_score(per_class))
        metrics.update(self.get_iou_score(per_class))
        metrics.update(self.get_accuracy())
        metrics.update(self.get_precision_recall(per_class))
        
        return metrics
    
    def print_metrics(self, per_class: bool = True):
        """Print formatted metrics"""
        metrics = self.get_all_metrics(per_class)
        
        print("\n" + "=" * 60)
        print("SEGMENTATION METRICS")
        print("=" * 60)
        
        # Overall metrics
        print("\nOverall Metrics:")
        print(f"  Mean Dice Score: {metrics['mean_dice']:.4f}")
        print(f"  Mean Dice (no BG): {metrics['mean_dice_no_bg']:.4f}")
        print(f"  Mean IoU: {metrics['mean_iou']:.4f}")
        print(f"  Mean IoU (no BG): {metrics['mean_iou_no_bg']:.4f}")
        print(f"  Overall Accuracy: {metrics['overall_accuracy']:.4f}")
        print(f"  Mean F1 Score: {metrics['mean_f1']:.4f}")
        
        # Per-class metrics
        if per_class:
            print("\nPer-Class Metrics:")
            print(f"{'Class':<15} {'Dice':<8} {'IoU':<8} {'Prec':<8} {'Recall':<8} {'F1':<8}")
            print("-" * 60)
            
            for i, name in enumerate(self.class_names):
                dice = metrics.get(f'dice_{name}', 0)
                iou = metrics.get(f'iou_{name}', 0)
                prec = metrics.get(f'precision_{name}', 0)
                rec = metrics.get(f'recall_{name}', 0)
                f1 = metrics.get(f'f1_{name}', 0)
                
                print(f"{name:<15} {dice:<8.4f} {iou:<8.4f} {prec:<8.4f} {rec:<8.4f} {f1:<8.4f}")


def calculate_hausdorff_distance(
    pred: np.ndarray,
    target: np.ndarray,
    percentile: float = 95.0
) -> float:
    """
    Calculate Hausdorff distance between predicted and target masks
    
    Args:
        pred: Predicted mask
        target: Ground truth mask
        percentile: Percentile for HD calculation (95 for HD95)
        
    Returns:
        Hausdorff distance
    """
    # Get contour points
    pred_points = np.argwhere(pred)
    target_points = np.argwhere(target)
    
    if len(pred_points) == 0 or len(target_points) == 0:
        return float('inf')
    
    # Calculate directed Hausdorff distances
    d_pred_to_target = directed_hausdorff(pred_points, target_points)[0]
    d_target_to_pred = directed_hausdorff(target_points, pred_points)[0]
    
    # Return maximum (symmetric Hausdorff distance)
    hd = max(d_pred_to_target, d_target_to_pred)
    
    if percentile < 100:
        # Calculate percentile HD
        distances_pred = np.min(np.linalg.norm(
            pred_points[:, np.newaxis] - target_points, axis=2
        ), axis=1)
        distances_target = np.min(np.linalg.norm(
            target_points[:, np.newaxis] - pred_points, axis=2
        ), axis=1)
        
        all_distances = np.concatenate([distances_pred, distances_target])
        hd = np.percentile(all_distances, percentile)
    
    return hd


def calculate_volume_similarity(
    pred: np.ndarray,
    target: np.ndarray
) -> float:
    """
    Calculate volume similarity between predicted and target masks
    
    Args:
        pred: Predicted mask
        target: Ground truth mask
        
    Returns:
        Volume similarity (1 - abs(V_pred - V_target) / (V_pred + V_target))
    """
    pred_volume = np.sum(pred)
    target_volume = np.sum(target)
    
    if pred_volume + target_volume == 0:
        return 1.0
    
    volume_diff = abs(pred_volume - target_volume)
    volume_sum = pred_volume + target_volume
    
    return 1 - (2 * volume_diff / volume_sum)