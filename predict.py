"""
Inference/Prediction script for new MRI scans
"""

import os
import sys
import argparse
from pathlib import Path

import torch
import numpy as np
import nibabel as nib
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models.model_factory import create_model
from src.utils.visualization import visualize_sample, load_color_map


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Run inference on MRI scans')
    
    # Model arguments
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--model', type=str, required=True,
                       choices=['unet', 'unet++', 'attention_unet', 
                               'deeplabv3', 'deeplabv3+', 'hrnet'],
                       help='Model architecture')
    parser.add_argument('--encoder', type=str, default='resnet34',
                       help='Encoder backbone (for U-Net/DeepLab models)')
    
    # Input arguments
    parser.add_argument('--input', type=str, required=True,
                       help='Path to input NIfTI file or directory')
    parser.add_argument('--output-dir', type=str, default='predictions',
                       help='Directory to save predictions')
    
    # Processing arguments
    parser.add_argument('--image-size', type=int, default=256,
                       help='Input image size for model')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for inference')
    parser.add_argument('--save-nifti', action='store_true',
                       help='Save predictions as NIfTI files')
    parser.add_argument('--save-visualization', action='store_true',
                       help='Save visualization images')
    parser.add_argument('--overlay-alpha', type=float, default=0.5,
                       help='Transparency for overlay visualization')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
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
            encoder_weights=None
        )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from: {checkpoint_path}")
    
    return model


def preprocess_volume(volume_data, target_size=(256, 256)):
    """Preprocess 3D volume for inference"""
    
    # Rotate 90 degrees left for correct orientation
    volume_data = np.rot90(volume_data, k=1, axes=(0, 1))
    
    # Process each slice
    processed_slices = []
    for i in range(volume_data.shape[2]):
        slice_data = volume_data[:, :, i]
        
        # Resize if needed
        if slice_data.shape[:2] != target_size:
            slice_data = cv2.resize(slice_data, target_size[::-1], interpolation=cv2.INTER_LINEAR)
        
        # Normalize
        if slice_data.max() > slice_data.min():
            slice_data = (slice_data - slice_data.min()) / (slice_data.max() - slice_data.min())
        
        processed_slices.append(slice_data)
    
    return np.stack(processed_slices, axis=0)


def predict_volume(model, volume_data, device, batch_size=8):
    """Run inference on a 3D volume"""
    
    num_slices = volume_data.shape[0]
    predictions = []
    
    # Process in batches
    for i in range(0, num_slices, batch_size):
        batch_slices = volume_data[i:min(i+batch_size, num_slices)]
        
        # Add channel dimension and convert to tensor
        batch_tensor = torch.from_numpy(batch_slices).unsqueeze(1).float().to(device)
        
        # Run inference
        with torch.no_grad():
            batch_pred = model(batch_tensor)
            batch_pred = torch.argmax(batch_pred, dim=1)
        
        predictions.append(batch_pred.cpu().numpy())
    
    # Concatenate predictions
    predictions = np.concatenate(predictions, axis=0)
    
    return predictions


def postprocess_predictions(predictions, original_shape):
    """Postprocess predictions to match original volume shape"""
    
    # Resize predictions back to original shape if needed
    if predictions.shape[1:] != original_shape[:2]:
        processed = []
        for i in range(predictions.shape[0]):
            pred_slice = predictions[i]
            pred_slice = cv2.resize(pred_slice.astype(np.float32), 
                                   (original_shape[1], original_shape[0]), 
                                   interpolation=cv2.INTER_NEAREST)
            processed.append(pred_slice)
        predictions = np.stack(processed, axis=0)
    
    # Rotate back to original orientation
    predictions = np.rot90(predictions, k=-1, axes=(1, 2))
    
    # Transpose to match original dimension order
    predictions = np.transpose(predictions, (1, 2, 0))
    
    return predictions


def save_nifti(predictions, reference_nifti, output_path):
    """Save predictions as NIfTI file"""
    
    # Create NIfTI image with same affine as reference
    pred_nifti = nib.Nifti1Image(predictions.astype(np.uint8), 
                                 reference_nifti.affine,
                                 reference_nifti.header)
    
    # Save
    nib.save(pred_nifti, output_path)
    print(f"Saved NIfTI: {output_path}")


def save_visualization(image_data, prediction_data, output_dir, volume_name, alpha=0.5):
    """Save visualization of predictions"""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get color map
    label_map, label_colors, custom_cmap = load_color_map()
    
    # Visualize middle slices
    slices_to_viz = [
        image_data.shape[2] // 4,
        image_data.shape[2] // 2,
        3 * image_data.shape[2] // 4
    ]
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    
    for i, slice_idx in enumerate(slices_to_viz):
        # Original image
        axes[i, 0].imshow(image_data[:, :, slice_idx], cmap='gray')
        axes[i, 0].set_title(f'Original (Slice {slice_idx})')
        axes[i, 0].axis('off')
        
        # Prediction
        axes[i, 1].imshow(prediction_data[:, :, slice_idx], cmap=custom_cmap, vmin=0, vmax=9)
        axes[i, 1].set_title(f'Prediction (Slice {slice_idx})')
        axes[i, 1].axis('off')
        
        # Overlay
        overlay = create_overlay(image_data[:, :, slice_idx], 
                                prediction_data[:, :, slice_idx],
                                label_colors, alpha)
        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title(f'Overlay (Slice {slice_idx})')
        axes[i, 2].axis('off')
    
    plt.suptitle(f'Predictions for {volume_name}', fontsize=16)
    plt.tight_layout()
    
    output_path = output_dir / f'{volume_name}_visualization.png'
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    
    print(f"Saved visualization: {output_path}")


def create_overlay(image, mask, label_colors, alpha=0.5):
    """Create overlay visualization"""
    
    # Normalize image
    if image.max() > image.min():
        image = (image - image.min()) / (image.max() - image.min())
    
    # Convert to RGB
    img_rgb = np.stack([image, image, image], axis=-1)
    
    # Create colored mask
    mask_rgb = np.zeros_like(img_rgb)
    for label_id, color in label_colors.items():
        mask_rgb[mask == label_id] = color[:3] if len(color) > 3 else color
    
    # Create overlay
    overlay = img_rgb.copy()
    mask_pixels = mask > 0
    overlay[mask_pixels] = (1 - alpha) * img_rgb[mask_pixels] + alpha * mask_rgb[mask_pixels]
    
    return overlay


def process_single_file(input_path, model, device, args):
    """Process a single NIfTI file"""
    
    print(f"\nProcessing: {input_path}")
    
    # Load NIfTI file
    nifti = nib.load(input_path)
    volume_data = nifti.get_fdata().astype(np.float32)
    original_shape = volume_data.shape
    
    print(f"  Original shape: {original_shape}")
    
    # Preprocess
    processed_volume = preprocess_volume(volume_data, target_size=(args.image_size, args.image_size))
    print(f"  Processed shape: {processed_volume.shape}")
    
    # Run inference
    predictions = predict_volume(model, processed_volume, device, batch_size=args.batch_size)
    print(f"  Predictions shape: {predictions.shape}")
    
    # Postprocess
    predictions = postprocess_predictions(predictions, original_shape)
    print(f"  Final shape: {predictions.shape}")
    
    # Get volume name
    volume_name = Path(input_path).stem.replace('.nii', '')
    
    # Save NIfTI
    if args.save_nifti:
        output_path = Path(args.output_dir) / 'nifti' / f'{volume_name}_pred.nii.gz'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_nifti(predictions, nifti, output_path)
    
    # Save visualization
    if args.save_visualization:
        save_visualization(volume_data, predictions, 
                         Path(args.output_dir) / 'visualizations',
                         volume_name, args.overlay_alpha)
    
    # Print statistics
    unique_labels, counts = np.unique(predictions, return_counts=True)
    print(f"  Predicted labels: {unique_labels.tolist()}")
    print(f"  Label distribution:")
    
    label_map, _, _ = load_color_map()
    for label, count in zip(unique_labels, counts):
        percentage = (count / predictions.size) * 100
        label_name = label_map.get(int(label), f"Unknown({label})")
        print(f"    {label_name}: {count:,} voxels ({percentage:.2f}%)")


def main():
    """Main inference function"""
    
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
    print("Loading model...")
    model = load_model(
        args.checkpoint,
        args.model,
        args.encoder,
        args.device
    )
    
    # Get input files
    input_path = Path(args.input)
    if input_path.is_file():
        # Single file
        input_files = [input_path]
    elif input_path.is_dir():
        # Directory of files
        input_files = list(input_path.glob('*.nii.gz'))
        if not input_files:
            input_files = list(input_path.glob('*.nii'))
    else:
        raise ValueError(f"Input path does not exist: {input_path}")
    
    print(f"\nFound {len(input_files)} file(s) to process")
    
    # Process each file
    for input_file in tqdm(input_files, desc="Processing volumes"):
        try:
            process_single_file(input_file, model, args.device, args)
        except Exception as e:
            print(f"Error processing {input_file}: {str(e)}")
            continue
    
    print("\n" + "="*60)
    print("INFERENCE COMPLETED")
    print("="*60)
    print(f"Results saved to: {args.output_dir}")
    
    return 0


if __name__ == "__main__":
    exit(main())