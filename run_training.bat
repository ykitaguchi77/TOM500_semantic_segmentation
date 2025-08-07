@echo off
echo ==========================================
echo TOM500 Segmentation Training
echo ==========================================
echo.

REM Activate virtual environment
call venv\Scripts\activate.bat

echo Select model to train:
echo 1. U-Net (Recommended for first training)
echo 2. DeepLabV3+
echo 3. HRNetV2 (Fastest, smallest)
echo.

set /p model_choice="Enter your choice (1-3): "

if "%model_choice%"=="1" (
    set config=configs/unet_config.yaml
    set model_name=U-Net
) else if "%model_choice%"=="2" (
    set config=configs/deeplabv3plus_config.yaml
    set model_name=DeepLabV3+
) else if "%model_choice%"=="3" (
    set config=configs/hrnet_config.yaml
    set model_name=HRNetV2
) else (
    echo Invalid choice!
    pause
    exit /b 1
)

echo.
echo Starting training with %model_name%...
echo Configuration: %config%
echo.

REM Run training
python train.py --config %config%

echo.
echo Training completed!
pause