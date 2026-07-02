import os
import random
import numpy as np
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as F

def get_motion_blur_kernel(size=15, angle=0):
    """Generates a 2D motion blur kernel with a given size and angle."""
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    angle_rad = np.radians(angle)
    
    # Calculate line endpoints passing through the center
    dx = np.cos(angle_rad)
    dy = np.sin(angle_rad)
    
    for i in range(size):
        offset = i - center
        x = int(round(center + offset * dx))
        y = int(round(center + offset * dy))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
            
    # Normalize kernel
    kernel_sum = kernel.sum()
    if kernel_sum > 0:
        kernel /= kernel_sum
    else:
        kernel[center, center] = 1.0
    return kernel

def apply_motion_blur(img_np, max_kernel_size=15):
    """Applies motion blur to a numpy image (H, W, C) with random size and angle."""
    size = random.choice([5, 7, 9, 11, 13, 15])
    if size > max_kernel_size:
        size = max_kernel_size
    angle = random.uniform(0, 360)
    kernel = get_motion_blur_kernel(size, angle)
    blurred = cv2.filter2D(img_np, -1, kernel)
    return blurred

def apply_gaussian_blur(img_np, max_kernel_size=15):
    """Applies Gaussian blur with a random kernel size and standard deviation."""
    size = random.choice([3, 5, 7, 9, 11, 13, 15])
    if size > max_kernel_size:
        size = max_kernel_size
    sigma = random.uniform(0.5, 3.0)
    blurred = cv2.GaussianBlur(img_np, (size, size), sigma)
    return blurred

class BlurDataset(Dataset):
    """
    Custom Dataset for training Image Deblurring and Super-Resolution models.
    Reads high-quality (sharp) images from a folder and applies synthetic degradations.
    """
    def __init__(self, image_dir, task="deblur", scale=4, patch_size=256, is_train=True):
        """
        Args:
            image_dir (str): Directory containing sharp high-quality images.
            task (str): "deblur" for deblurring model, "sr" for super-resolution model.
            scale (int): Downscaling factor for super-resolution task.
            patch_size (int): Dimensions of the square patch to crop (saves GPU memory).
            is_train (bool): True for training (uses random cropping & flipping), False for validation.
        """
        self.image_dir = image_dir
        self.task = task.lower()
        self.scale = scale
        self.patch_size = patch_size
        self.is_train = is_train
        
        # Collect all valid image paths
        self.image_paths = []
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        if os.path.exists(image_dir):
            for filename in os.listdir(image_dir):
                ext = os.path.splitext(filename)[1].lower()
                if ext in valid_extensions:
                    self.image_paths.append(os.path.join(image_dir, filename))
        
        if len(self.image_paths) == 0:
            print(f"Warning: No valid images found in {image_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load high-quality image
        img_path = self.image_paths[idx]
        hr_image = Image.open(img_path).convert("RGB")
        
        # Data augmentation and cropping
        if self.is_train:
            # Check if image is smaller than patch size
            w, h = hr_image.size
            if w < self.patch_size or h < self.patch_size:
                # Resize keeping aspect ratio
                new_w = max(w, self.patch_size)
                new_h = max(h, self.patch_size)
                if new_w != w or new_h != h:
                    hr_image = hr_image.resize((new_w, new_h), Image.Resampling.BICUBIC)
            
            # Random crop to patch size
            i, j, h, w = transforms.RandomCrop.get_params(hr_image, output_size=(self.patch_size, self.patch_size))
            hr_image = F.crop(hr_image, i, j, h, w)
            
            # Random horizontal / vertical flips
            if random.random() > 0.5:
                hr_image = F.hflip(hr_image)
            if random.random() > 0.5:
                hr_image = F.vflip(hr_image)
        else:
            # For validation, crop central patch or resize to multiple of 8 (for U-Net down/up sampling)
            w, h = hr_image.size
            # Crop to a multiple of 16 to avoid U-Net shape mismatches
            new_w = (w // 16) * 16
            new_h = (h // 16) * 16
            if new_w > 0 and new_h > 0 and (new_w != w or new_h != h):
                hr_image = F.center_crop(hr_image, (new_h, new_w))
                
        # Convert HR image to numpy array for CV2 degradation filters
        hr_np = np.array(hr_image)
        
        if self.task == "deblur":
            # Apply motion or Gaussian blur randomly
            if random.random() > 0.5:
                lr_np = apply_motion_blur(hr_np)
            else:
                lr_np = apply_gaussian_blur(hr_np)
                
            # Convert back to PIL
            lr_image = Image.fromarray(lr_np)
            
        elif self.task == "sr":
            # Downsample using bicubic, then upsample back to match resolution for SRCNN input
            h_hr, w_hr = hr_np.shape[:2]
            w_lr = w_hr // self.scale
            h_lr = h_hr // self.scale
            
            # Downscale
            lr_np = cv2.resize(hr_np, (w_lr, h_lr), interpolation=cv2.INTER_CUBIC)
            # Upscale back to match original size (as required by SRCNN)
            lr_np = cv2.resize(lr_np, (w_hr, h_hr), interpolation=cv2.INTER_CUBIC)
            
            lr_image = Image.fromarray(lr_np)
        else:
            raise ValueError(f"Unsupported task: {self.task}")
            
        # Convert to tensor and normalize to [0, 1]
        hr_tensor = transforms.ToTensor()(hr_image)
        lr_tensor = transforms.ToTensor()(lr_image)
        
        return lr_tensor, hr_tensor

if __name__ == "__main__":
    # Test synthetic generators
    dummy_img = np.zeros((256, 256, 3), dtype=np.uint8)
    # Add a white square to check blur effect
    cv2.rectangle(dummy_img, (80, 80), (170, 170), (255, 255, 255), -1)
    
    m_blur = apply_motion_blur(dummy_img)
    g_blur = apply_gaussian_blur(dummy_img)
    print("Synthetic blur generation tested successfully.")
