import os
import argparse
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from PIL import Image, ImageDraw
import numpy as np

from model import DeblurUNet, SRCNN
from dataset import BlurDataset
from utils import calculate_psnr

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def create_dummy_images(dest_dir, count=5, size=(512, 512)):
    """Creates synthetic high-quality images with patterns for testing/dry-runs."""
    os.makedirs(dest_dir, exist_ok=True)
    print(f"Creating {count} synthetic test images in {dest_dir}...")
    for i in range(count):
        # Generate image with random colors and geometric shapes
        img = Image.new("RGB", size, color=(random.randint(50, 200), random.randint(50, 200), random.randint(50, 200)))
        draw = ImageDraw.Draw(img)
        # Draw some sharp shapes
        draw.ellipse([50, 50, 200, 200], fill=(255, 0, 0), outline=(255, 255, 255), width=3)
        draw.rectangle([250, 100, 450, 300], fill=(0, 255, 0), outline=(0, 0, 0), width=5)
        draw.line([0, 0, size[0], size[1]], fill=(0, 0, 255), width=8)
        draw.line([0, size[1], size[0], 0], fill=(255, 255, 0), width=8)
        
        # Draw some text
        try:
            draw.text((100, 400), f"Test Image {i}", fill=(255, 255, 255))
        except IOError:
            pass
            
        img.save(os.path.join(dest_dir, f"dummy_{i}.png"))

def train_model(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Check if dataset path exists, otherwise create dummy images
    if not os.path.exists(args.image_dir) or len(os.listdir(args.image_dir)) == 0:
        print(f"Directory '{args.image_dir}' is empty or does not exist.")
        dummy_dir = os.path.join(args.image_dir)
        create_dummy_images(dummy_dir, count=8)
        
    # Instantiate dataset
    full_dataset = BlurDataset(
        image_dir=args.image_dir,
        task=args.task,
        scale=args.scale,
        patch_size=args.patch_size,
        is_train=True
    )
    
    if len(full_dataset) == 0:
        raise ValueError(f"No training images found in '{args.image_dir}'")
        
    # Split into train/validation sets
    val_size = int(len(full_dataset) * args.val_split)
    # Ensure val_size is at least 1 if dataset is not empty
    if val_size == 0 and len(full_dataset) > 1:
        val_size = 1
    train_size = len(full_dataset) - val_size
    
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Override validation dataset settings to disable training augmentations
    val_dataset.dataset.is_train = False
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    print(f"Dataset summary: {len(train_dataset)} training samples, {len(val_dataset)} validation samples.")
    
    # Instantiate the model
    if args.task == "deblur":
        model = DeblurUNet().to(device)
        model_name = "DeblurUNet"
    elif args.task == "sr":
        model = SRCNN().to(device)
        model_name = "SRCNN"
    else:
        raise ValueError(f"Unsupported task: {args.task}")
        
    # Define Loss and Optimizer
    # L1 Loss (MAE) is generally preferred for image enhancement over L2 Loss (MSE)
    # as it prevents oversmoothing and preserves sharp details.
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    best_val_loss = float("inf")
    best_val_psnr = -1.0
    
    print(f"Starting training for {args.epochs} epochs...")
    
    for epoch in range(1, args.epochs + 1):
        # --- TRAINING PHASE ---
        model.train()
        train_loss = 0.0
        for lr_batch, hr_batch in train_loader:
            lr_batch = lr_batch.to(device)
            hr_batch = hr_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(lr_batch)
            loss = criterion(outputs, hr_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * lr_batch.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # --- VALIDATION PHASE ---
        model.eval()
        val_loss = 0.0
        val_psnr = 0.0
        
        with torch.no_grad():
            for lr_val, hr_val in val_loader:
                lr_val = lr_val.to(device)
                hr_val = hr_val.to(device)
                
                outputs_val = model(lr_val)
                loss_val = criterion(outputs_val, hr_val)
                val_loss += loss_val.item() * lr_val.size(0)
                
                # Convert back to numpy to calculate PSNR
                outputs_np = outputs_val.squeeze(0).cpu().numpy().transpose(1, 2, 0)
                hr_np = hr_val.squeeze(0).cpu().numpy().transpose(1, 2, 0)
                
                # Scale numpy arrays back to 0-255 range for cv2/skimage PSNR calculations
                outputs_np = np.clip(outputs_np * 255.0, 0, 255).astype(np.uint8)
                hr_np = np.clip(hr_np * 255.0, 0, 255).astype(np.uint8)
                
                val_psnr += calculate_psnr(hr_np, outputs_np)
                
        val_loss /= len(val_loader.dataset)
        val_psnr /= len(val_loader.dataset)
        
        print(f"Epoch [{epoch}/{args.epochs}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val PSNR: {val_psnr:.2f} dB")
        
        # Save model weights if PSNR improves
        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
            torch.save(model.state_dict(), args.save_path)
            print(f"  => Saved new best model checkpoint to '{args.save_path}'")
            
    print("\nTraining completed!")
    print(f"Best Validation Loss: {best_val_loss:.4f} | Best Validation PSNR: {best_val_psnr:.2f} dB")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom neural network for Image Deblurring or Super-Resolution")
    parser.add_argument("--image_dir", type=str, default="data/sharp", help="Path to directory containing ground-truth sharp images")
    parser.add_argument("--task", type=str, default="deblur", choices=["deblur", "sr"], help="Task to train for: 'deblur' or 'sr'")
    parser.add_argument("--scale", type=int, default=4, help="Upscale factor for super-resolution task")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for training")
    parser.add_argument("--patch_size", type=int, default=256, help="Square patch size to crop from high-resolution images")
    parser.add_argument("--val_split", type=float, default=0.2, help="Fraction of dataset used for validation")
    parser.add_argument("--save_path", type=str, default="checkpoints/best_deblur_model.pth", help="File path to save the best model weights")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    # Auto-adjust save filename based on task if default is kept
    if args.save_path == "checkpoints/best_deblur_model.pth" and args.task == "sr":
        args.save_path = "checkpoints/best_sr_model.pth"
        
    train_model(args)
