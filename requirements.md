# Orbital MRI Semantic Segmentation Requirements

## Project Overview
眼窩MRI画像（TOM500データセット）に対して、9つの解剖学的構造をセグメンテーションする深層学習モデルの開発。

## Dataset
- **Training**: 399患者 × 20スライス = 7,980枚の2D画像
- **Validation**: 100患者 × 20スライス = 2,000枚の2D画像
- **Input Size**: 512×512 → 256×256にリサイズ
- **Classes**: 10クラス（背景 + 9構造）

### Label Mapping
| ID | Structure | Description |
|----|-----------|-------------|
| 0 | Background | 背景 |
| 1 | SR | Superior Rectus (上直筋) |
| 2 | LR | Lateral Rectus (外直筋) |
| 3 | MR | Medial Rectus (内直筋) |
| 4 | IR | Inferior Rectus (下直筋) |
| 5 | ON | Optic Nerve (視神経) |
| 6 | FAT | Orbital Fat (眼窩脂肪) |
| 7 | LG | Lacrimal Gland (涙腺) |
| 8 | SO | Superior Oblique (上斜筋) |
| 9 | EB | Eyeball (眼球) |

## Models
以下の3つのモデルを実装・比較：

### 1. DeepLabV3+
- **Backbone**: ResNet50/ResNet101
- **特徴**: Atrous Spatial Pyramid Pooling (ASPP)
- **利点**: 複数スケールの特徴を効率的に捕捉

### 2. HRNetV2
- **特徴**: 高解像度表現を維持
- **利点**: 細かい構造（SO、ONなど）の検出に有利

### 3. U-Net
- **Backbone**: ResNet34/EfficientNet-B0
- **特徴**: Skip connection による詳細保持
- **利点**: 医用画像セグメンテーションの標準モデル

## Training Configuration

### Data Processing
- **アプローチ**: 2D（各スライスを独立画像として処理）
- **患者レベル分割**: 同一患者のスライスは訓練/検証で分離
- **入力サイズ**: 256×256（512×512からリサイズ）
- **正規化**: ImageNet統計値または医用画像用カスタム値

### Data Augmentation
```python
augmentations = {
    "RandomRotate": {"limit": 15},           # ±15度回転
    "HorizontalFlip": {"p": 0.5},            # 左右反転
    "ElasticTransform": {                    # 弾性変形
        "alpha": 120,
        "sigma": 6,
        "p": 0.3
    },
    "RandomResizedCrop": {                   # ランダムクロップ&リサイズ
        "scale": (0.8, 1.2),
        "ratio": (0.9, 1.1),
        "p": 0.3
    },
    "RandomBrightnessContrast": {            # 明度・コントラスト
        "brightness_limit": 0.2,
        "contrast_limit": 0.2,
        "p": 0.3
    }
}
```

### Training Parameters
- **Hardware**: RTX 3080 (10GB VRAM)
- **Batch Size**: 8-16（メモリに応じて調整）
- **Optimizer**: AdamW
- **Learning Rate**: 1e-4 with cosine annealing
- **Epochs**: 100-200
- **Early Stopping**: Patience 20
- **Loss Function**: CrossEntropyLoss（初期実装）
  - 将来的にDice Loss、Focal Lossを検討

### Framework
- **Base**: PyTorch
- **Segmentation Library**: segmentation_models_pytorch (smp)
- **Data Loading**: Custom PyTorch Dataset/DataLoader
- **Augmentation**: Albumentations

## Evaluation Metrics

### Primary Metrics
1. **Mean Dice Score**: 全クラスの平均Dice係数
2. **Class-wise Dice**: 各構造個別のDice係数

### Secondary Metrics
3. **IoU (Jaccard Index)**: Intersection over Union
4. **95% Hausdorff Distance**: 境界精度の評価
5. **Volume Similarity**: 予測体積と正解体積の一致度
6. **Sensitivity (Recall)**: 真陽性率
7. **Specificity**: 真陰性率
8. **Precision**: 精度

### Evaluation Strategy
- 患者ごとに全スライスで評価し、患者単位で集計
- クラス不均衡を考慮した重み付き平均も計算

## Implementation Structure

```
MRI_TOM/
├── src/
│   ├── data/
│   │   ├── dataset.py          # Custom Dataset class
│   │   ├── transforms.py       # Augmentation pipelines
│   │   └── dataloader.py       # DataLoader utilities
│   ├── models/
│   │   ├── deeplabv3plus.py    # DeepLabV3+ implementation
│   │   ├── hrnet.py            # HRNetV2 implementation
│   │   ├── unet.py             # U-Net implementation
│   │   └── model_factory.py    # Model instantiation
│   ├── training/
│   │   ├── trainer.py          # Training loop
│   │   ├── losses.py           # Loss functions
│   │   └── optimizers.py       # Optimizer configurations
│   ├── evaluation/
│   │   ├── metrics.py          # Metric calculations
│   │   └── visualizer.py       # Result visualization
│   └── utils/
│       ├── config.py           # Configuration management
│       └── logger.py           # Logging utilities
├── configs/
│   ├── deeplabv3plus.yaml      # DeepLabV3+ config
│   ├── hrnet.yaml              # HRNet config
│   └── unet.yaml               # U-Net config
├── scripts/
│   ├── train.py                # Training script
│   ├── evaluate.py             # Evaluation script
│   └── predict.py              # Inference script
├── notebooks/
│   ├── data_analysis.ipynb     # Data exploration
│   └── results_analysis.ipynb  # Result analysis
└── requirements.txt             # Dependencies
```

## Development Phases

### Phase 1: Data Pipeline (Week 1)
- [ ] Dataset class implementation
- [ ] Data augmentation setup
- [ ] DataLoader with patient-level splitting
- [ ] Verification with visualization

### Phase 2: Model Implementation (Week 1-2)
- [ ] U-Net baseline implementation
- [ ] DeepLabV3+ implementation
- [ ] HRNetV2 implementation
- [ ] Model validation (shape checks)

### Phase 3: Training Pipeline (Week 2)
- [ ] Training loop implementation
- [ ] Loss function setup
- [ ] Metric calculation
- [ ] Checkpointing and logging

### Phase 4: Experiments (Week 3-4)
- [ ] Baseline training (U-Net)
- [ ] DeepLabV3+ training
- [ ] HRNetV2 training
- [ ] Hyperparameter tuning

### Phase 5: Evaluation & Analysis (Week 4)
- [ ] Comprehensive evaluation
- [ ] Error analysis
- [ ] Visualization of results
- [ ] Performance comparison

## Success Criteria
- **Mean Dice Score > 0.85** across all structures
- **Individual Dice Score > 0.75** for small structures (SO, LG)
- **Inference time < 100ms** per image on RTX 3080

## Future Enhancements
1. **Loss Functions**: Dice Loss, Focal Loss for class imbalance
2. **Post-processing**: CCA, morphological operations
3. **2.5D/3D Approaches**: Volumetric context utilization
4. **Ensemble Methods**: Model combination for better performance
5. **TTA (Test Time Augmentation)**: Improved inference

## Dependencies
```txt
torch>=2.0.0
torchvision>=0.15.0
segmentation-models-pytorch>=0.3.3
albumentations>=1.3.0
nibabel>=5.0.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
opencv-python>=4.8.0
tqdm>=4.65.0
tensorboard>=2.13.0
pyyaml>=6.0
```

## Notes
- 初期実装はシンプルに保ち、段階的に改良
- RTX 3080のメモリ制限を考慮し、必要に応じてgradient accumulation使用
- 患者レベルでのデータ分割を厳守（data leakage防止）
- 全ての実験結果を記録し、再現可能性を確保