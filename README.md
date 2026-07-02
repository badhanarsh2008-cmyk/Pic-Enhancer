# Neural Image Enhancer

A modular, high-performance neural-network-based system to enhance blurry and low-resolution images. 

This project provides two distinct paradigms for image enhancement:
1. **State-of-the-Art Pre-trained Models** (EDSR, FSRCNN, LapSRN, ESPCN) via OpenCV's DNN Super-Resolution module for immediate, top-level upscaling and sharpening.
2. **Custom Trainable PyTorch Models** (a ResNet/U-Net based deblurrer and an SRCNN) with built-in synthetic training pair generators (applying random Gaussian and realistic camera-shake motion blur on-the-fly).

---

## File Structure & Module Responsibilities

The project is structured modularly to separate model definitions, dataset pipelines, training, and inference:

- **[model.py](file:///c:/onedrive/Desktop/github/pic_enhancer/model.py)**: Contains PyTorch neural network definitions.
  - `DeblurUNet`: A U-Net architecture with residual layers and Instance Normalization designed to remove complex blurs while preserving resolutions.
  - `SRCNN`: The classic Super-Resolution Convolutional Neural Network ( Dong et al. ) for upscaling.
- **[dataset.py](file:///c:/onedrive/Desktop/github/pic_enhancer/dataset.py)**: Handles data loading and synthetic image degradation.
  - `BlurDataset`: Loads high-resolution images, crops random patches (to handle arbitrary image sizes and fit memory), and applies synthetic Gaussian/motion blurs or downsampling to create training pairs.
- **[train.py](file:///c:/onedrive/Desktop/github/pic_enhancer/train.py)**: The training pipeline.
  - Manages training and validation loops with GPU/CUDA acceleration.
  - Computes PSNR validation metrics after each epoch.
  - Saves the best checkpoint based on validation performance.
  - Automatically generates dummy datasets of shape patterns if run without any input data.
- **[enhance.py](file:///c:/onedrive/Desktop/github/pic_enhancer/enhance.py)**: The primary command-line tool for image enhancement.
  - Configures model parameters and runs inference.
  - Supports both pre-trained OpenCV models and custom PyTorch checkpoints.
  - Automatically pads inputs for the U-Net architecture and crops outputs to ensure compatibility with any image size.
  - Generates side-by-side original-vs-enhanced visual comparisons.
- **[utils.py](file:///c:/onedrive/Desktop/github/pic_enhancer/utils.py)**: General utilities.
  - Downloads model weight files from Github repositories on demand.
  - Computes PSNR (Peak Signal-to-Noise Ratio) and SSIM (Structural Similarity Index) for quality assessment.

---

## Installation

Ensure you have Python 3 installed. Install the required dependencies:

```bash
pip install torch torchvision opencv-contrib-python pillow scikit-image numpy
```

---

## Quick Start: Using Pre-trained SOTA Models

You can run top-level super-resolution immediately without any training. The program will automatically download the required model weights file on its first run.

Supported pre-trained models:
* `edsr`: Highest quality (slower, deep residual network)
* `fsrcnn`: Very fast with high quality
* `lapsrn`: Deep Laplacian pyramid network
* `espcn`: Highly efficient sub-pixel network

### 1. Enhance a Single Image
Run the following command to upscale a low-resolution or blurry image by a factor of 4 using `fsrcnn` and generate a side-by-side comparison:

```bash
python enhance.py --input path/to/blurry.png --output path/to/enhanced.png --model fsrcnn --scale 4 --show_diff
```

This generates:
* `path/to/enhanced.png`: The enhanced upscaled image.
* `path/to/enhanced_compare.png`: A side-by-side comparison of the original vs enhanced image.

### 2. Batch Process a Directory of Images
To enhance all images inside a directory:

```bash
python enhance.py --input path/to/input_folder --output path/to/output_folder --model edsr --scale 2 --show_diff
```

---

## Custom PyTorch Training & Deblurring

If you have specific blurry images and want to train a custom model to clean them up:

### 1. Prepare your Dataset
Place sharp, high-quality images in a folder (e.g. `data/sharp`). The dataset pipeline will automatically degrade these images on-the-fly to teach the neural model how to revert blur.

*Note: If you run the training script without creating this directory, it will automatically generate 8 synthetic geometric pattern images in `data/sharp` so you can test the code instantly.*

### 2. Train the Model
To train the `DeblurUNet` model for image deblurring:

```bash
python train.py --image_dir data/sharp --task deblur --epochs 20 --batch_size 4 --save_path checkpoints/best_deblur_model.pth
```

To train the `SRCNN` model for custom super-resolution:

```bash
python train.py --image_dir data/sharp --task sr --scale 4 --epochs 20 --batch_size 4 --save_path checkpoints/best_sr_model.pth
```

### 3. Enhance Images using the Custom Model
To run your custom-trained deblurring model:

```bash
python enhance.py --input path/to/blurry_image.png --output path/to/deblurred_image.png --model custom_deblur --checkpoint checkpoints/best_deblur_model.pth --show_diff
```

To run your custom-trained super-resolution model:

```bash
python enhance.py --input path/to/lowres_image.png --output path/to/superres_image.png --model custom_sr --checkpoint checkpoints/best_sr_model.pth --scale 4 --show_diff
```

---

## Quality Metrics & Verification

If you have the original sharp ground-truth image for reference, you can supply it to measure the numerical improvement:

```bash
python enhance.py --input path/to/blurry.png --output path/to/enhanced.png --model custom_deblur --checkpoint checkpoints/best_deblur_model.pth --ground_truth path/to/sharp_ground_truth.png
```

It will print the exact **PSNR** (Peak Signal-to-Noise Ratio) and **SSIM** (Structural Similarity Index) changes, demonstrating the performance of the neural network.
