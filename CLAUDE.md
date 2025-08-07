# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Context

MRI_TOM is a semantic segmentation system for orbital MRI scans using the TOM500 dataset (Thyroid-associated Orbitopathy MRI). The system segments 9 anatomical structures in T2-weighted MRI scans from patients with Thyroid Eye Disease.

## Environment Setup

### Python Requirements
- Python 3.11 required (Python 3.13 has compatibility issues with PyTorch CUDA)
- CUDA 12.6 compatible environment (check with `nvidia-smi`)

### Virtual Environment Commands
```bash
# Windows activation
venv\Scripts\activate.bat

# Install PyTorch with CUDA 12.6
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# Install other dependencies
pip install -r requirements.txt
```

### GPU Verification
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
```

## Key Commands

### Training
```bash
# Interactive training (recommended)
run_training.bat

# Direct training with config
python train.py --config configs/hrnet_config.yaml  # Fastest, 9.9M params
python train.py --config configs/unet_config.yaml    # Standard, 24.4M params
python train.py --config configs/deeplabv3plus_config.yaml  # High accuracy, 26.7M params

# Custom training parameters
python train.py --model unet --encoder resnet34 --epochs 100 --batch-size 8 --lr 0.0001 --use-amp --use-class-weights
```

### Evaluation & Inference
```bash
# Evaluate model
python evaluate.py --checkpoint checkpoints/best_hrnet_model.pth --model hrnet --save-predictions

# Generate evaluation report
python generate_report.py --output evaluation_report.md

# Run inference on new data
python predict.py --checkpoint checkpoints/best_model.pth --model unet --input scan.nii.gz --save-nifti
```

## Architecture Overview

### Data Pipeline (`src/data/`)
- **dataset.py**: Handles 3D NIfTI volumes → 2D slice conversion
  - Applies 90-degree rotation for correct orientation
  - Implements patient-level data splitting
  - Calculates class weights for imbalanced data
- **transforms.py**: Albumentations-based augmentation pipeline
  - Medical imaging specific: elastic deformation, rotation ±15°
  - Handles single-channel MRI data

### Model Architecture (`src/models/`)
- **model_factory.py**: Unified interface for all models
- **unet.py**: U-Net variants using segmentation_models_pytorch
- **deeplabv3plus.py**: DeepLabV3/V3+ with ASPP module
- **hrnet.py**: Custom HRNetV2 implementation with multi-resolution fusion

### Training System (`src/training/`)
- **trainer.py**: Main training loop with:
  - Mixed precision training (AMP)
  - Automatic checkpointing (best model + periodic saves)
  - Early stopping (patience=20)
  - Model metadata saved in checkpoints
- **losses.py**: Dice loss, focal loss, Tversky loss implementations

### Critical Data Details

#### Label Mapping (categories.json)
```python
0: Background
1: SR (Superior Rectus)
2: LR (Lateral Rectus)
3: MR (Medial Rectus)
4: IR (Inferior Rectus)
5: ON (Optic Nerve)
6: FAT (Orbital Fat)
7: LG (Lacrimal Gland)
8: SO (Superior Oblique)
9: EB (Eyeball)
```

#### Dataset Statistics
- Training: 399 volumes → 7,980 2D slices
- Validation: 100 volumes → 2,000 2D slices
- Original volume size: 512×512×20
- Processing size: 256×256 per slice

## Important Implementation Notes

### Model Naming Convention
- Checkpoints: `best_{model_name}_model.pth`
- Logs: `training_history_{model}_{encoder}.json`
- Results: `evaluation_results_{model}_{encoder}.json`

### Memory Optimization
- Default batch sizes: HRNet=12, U-Net=8, DeepLabV3+=6
- Use `cache_data: false` in configs if OOM errors occur
- Mixed precision training enabled by default

### Common Issues & Solutions

1. **ImportError with matplotlib in Jupyter**:
   ```python
   %matplotlib inline  # Add at notebook start
   ```

2. **CUDA not available**:
   - Ensure PyTorch CUDA version installed
   - Python 3.11 required (not 3.13)

3. **NaN loss during training**:
   - Check data normalization
   - Reduce learning rate
   - Verify class weights calculation

4. **PyTorch 2.6+ weights_only Error**:
   ```python
   # Error: _pickle.UnpicklingError: Weights only load failed
   # Solution: Add weights_only=False
   checkpoint = torch.load(path, map_location=device, weights_only=False)
   ```

5. **YAML Encoding Error (Windows)**:
   ```python
   # Error: UnicodeDecodeError: 'cp932' codec can't decode
   # Solution: Specify UTF-8 encoding
   with open(config_path, 'r', encoding='utf-8') as f:
   ```

6. **Dataset Rotation Issue**:
   - Training before 2025/01/08: k=1 rotation (incorrect)
   - Current setting: k=3 rotation (correct orientation)
   - Old checkpoints need k=1 for inference compatibility

### Serena MCP Integration
When available, use Serena MCP for:
- Semantic code search via `mcp__serena__find_symbol`
- Pattern search via `mcp__serena__search_for_pattern`
- Memory management in `.serena/memories/`

## Development Principles

- Keep implementations simple and readable
- Avoid creating unnecessary files or complex abstractions
- Document only non-obvious architectural decisions
- Use existing config files rather than command-line arguments when possible
- Test with 1 epoch before full training runs