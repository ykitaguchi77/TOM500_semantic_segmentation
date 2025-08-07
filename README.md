# MRI TOM500 Semantic Segmentation

Orbital MRI segmentation for Thyroid Eye Disease using the TOM500 dataset.

## 🎯 Overview

This project implements semantic segmentation for 9 anatomical structures in orbital MRI scans:
- Extraocular muscles (SR, LR, MR, IR, SO)
- Optic nerve (ON)
- Orbital fat (FAT)
- Lacrimal gland (LG)
- Eyeball (EB)

## 📊 Dataset

**TOM500**: 500 patients with thyroid eye disease
- Training: 399 volumes (7,980 2D slices)
- Validation: 100 volumes (2,000 2D slices)
- Image size: 512×512×20 per volume
- Format: NIfTI (.nii.gz)

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Activate virtual environment
.\venv\Scripts\activate.bat  # Windows
source venv/bin/activate      # Linux/Mac

# Install dependencies (if not already installed)
pip install -r requirements.txt
```

### 2. Training

#### Option A: Interactive Training (Recommended)
```bash
run_training.bat
```

#### Option B: Command Line Training
```bash
# Train U-Net
python train.py --config configs/unet_config.yaml

# Train DeepLabV3+
python train.py --config configs/deeplabv3plus_config.yaml

# Train HRNetV2 (fastest, smallest)
python train.py --config configs/hrnet_config.yaml
```

#### Option C: Custom Training
```bash
python train.py \
    --model unet \
    --encoder resnet34 \
    --epochs 100 \
    --batch-size 8 \
    --lr 0.0001 \
    --use-amp \
    --use-class-weights
```

### 3. Evaluation

```bash
# Evaluate trained model
python evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --model unet \
    --encoder resnet34 \
    --save-predictions
```

### 4. Inference

```bash
# Run inference on new MRI scans
python predict.py \
    --checkpoint checkpoints/best_model.pth \
    --model unet \
    --input path/to/scan.nii.gz \
    --save-nifti \
    --save-visualization
```

## 🏗️ Model Architectures

| Model | Parameters | Size | Features |
|-------|------------|------|----------|
| **U-Net** | 24.4M | 93MB | Standard, stable, good baseline |
| **U-Net++** | 26.1M | 99MB | Nested skip connections |
| **Attention U-Net** | 24.5M | 94MB | SCSE attention modules |
| **DeepLabV3+** | 26.7M | 102MB | ASPP, multi-scale features |
| **HRNetV2** | 9.9M | 38MB | Maintains high-resolution, lightweight |

## 📈 Training Details

### Hyperparameters
- **Optimizer**: AdamW
- **Learning Rate**: 1e-4 (cosine annealing)
- **Batch Size**: 8 (U-Net), 6 (DeepLabV3+), 12 (HRNet)
- **Input Size**: 256×256
- **Loss**: Dice Loss / Cross Entropy
- **Mixed Precision**: Enabled (RTX 3080)

### Data Augmentation
- Rotation: ±15°
- Horizontal flip
- Elastic deformation
- Random resized crop
- Brightness/contrast adjustment

### Class Weights
Automatically calculated to handle class imbalance:
- Background: 0.001 (very common)
- Small structures (SO, ON): 2.0-2.7 (rare)
- Large structures (FAT, EB): 0.1-0.3

## 📁 Project Structure

```
MRI_TOM/
├── TOM500/                  # Dataset
│   └── TOM500/
│       ├── train/
│       └── val/
├── src/                     # Source code
│   ├── data/               # Data loading & augmentation
│   ├── models/             # Model implementations
│   ├── training/           # Training utilities
│   ├── evaluation/         # Metrics & evaluation
│   └── utils/              # Visualization & helpers
├── configs/                 # Model configurations
├── checkpoints/            # Saved models
├── logs/                   # Training logs
├── outputs/                # Results & visualizations
├── train.py                # Training script
├── evaluate.py             # Evaluation script
├── predict.py              # Inference script
└── test_models.py          # Model testing

```

## 🔧 Requirements

### Hardware
- **GPU**: NVIDIA RTX 3080 (10GB) or better
- **RAM**: 16GB minimum, 32GB recommended
- **Storage**: 50GB for dataset and models

### Software
- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (for GPU training)

## 📊 Expected Performance

After 100 epochs of training:
- **Mean Dice Score**: 0.85-0.90
- **Mean IoU**: 0.75-0.82
- **Inference Speed**: ~50ms per slice (RTX 3080)

## 🎯 Tips for Best Results

1. **Start with HRNetV2** - Fastest training, good baseline
2. **Use class weights** - Important for small structures
3. **Enable mixed precision** - 2x faster training on RTX 3080
4. **Monitor validation metrics** - Early stopping prevents overfitting
5. **Try ensemble** - Combine predictions from multiple models

## 📝 Common Issues

### Out of Memory
- Reduce batch size in config file
- Disable caching (`cache_data: false`)
- Use smaller model (HRNetV2)

### Slow Training
- Enable mixed precision (`use_amp: true`)
- Reduce number of workers if CPU-bound
- Use SSD for dataset storage

### Poor Performance on Small Structures
- Enable class weights (`use_class_weights: true`)
- Try Focal Loss instead of Cross Entropy
- Increase rotation augmentation

## 📚 References

- [TOM500 Dataset](https://github.com/guest0417/TOM500)
- Zhang, H. et al. "TOM500: A Multi-Organ Annotated Orbital MRI Dataset for Thyroid Eye Disease" - Scientific Data (Nature, 2025)

## 🙏 Acknowledgments

This implementation uses:
- [segmentation_models_pytorch](https://github.com/qubvel/segmentation_models.pytorch)
- [Albumentations](https://github.com/albumentations-team/albumentations)
- [PyTorch](https://pytorch.org/)

## 📄 License

This project follows the CC0-1.0 license of the TOM500 dataset.