import os
import argparse
import cv2
import numpy as np
import torch

from model import DeblurUNet, SRCNN
from utils import get_model_path, calculate_psnr, calculate_ssim

def enhance_image(args):
    # Determine if we are using custom PyTorch or OpenCV pre-trained
    model_type = args.model.lower()
    is_custom = model_type in ["custom_deblur", "custom_sr"]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Check if input is file or directory
    if os.path.isdir(args.input):
        input_images = []
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for filename in os.listdir(args.input):
            ext = os.path.splitext(filename)[1].lower()
            if ext in valid_extensions:
                # Exclude output files if we are writing to the same directory
                if not filename.endswith("_enhanced.png") and not filename.endswith("_compare.png"):
                    input_images.append(os.path.join(args.input, filename))
        if len(input_images) == 0:
            print(f"No valid images found in directory: {args.input}")
            return
    else:
        if not os.path.exists(args.input):
            print(f"Input image path does not exist: {args.input}")
            return
        input_images = [args.input]
        
    # 2. Setup model
    custom_model = None
    cv_sr = None
    
    if is_custom:
        print(f"Loading custom PyTorch model '{model_type}' from checkpoint '{args.checkpoint}'...")
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f"Checkpoint file not found: {args.checkpoint}. Please run training first.")
            
        if model_type == "custom_deblur":
            custom_model = DeblurUNet().to(device)
        elif model_type == "custom_sr":
            custom_model = SRCNN().to(device)
            
        # Load weights
        state_dict = torch.load(args.checkpoint, map_location=device)
        custom_model.load_state_dict(state_dict)
        custom_model.eval()
        print("Custom PyTorch model loaded successfully.")
    else:
        print(f"Initializing OpenCV pre-trained model '{model_type}' (Scale x{args.scale})...")
        model_path = get_model_path(model_type, args.scale)
        cv_sr = cv2.dnn_superres.DnnSuperResImpl_create()
        cv_sr.readModel(model_path)
        cv_sr.setModel(model_type, args.scale)
        
        # Check if CUDA is available in OpenCV
        use_cuda = False
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                use_cuda = True
        except Exception:
            pass
            
        if use_cuda:
            try:
                cv_sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                cv_sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                print("Using GPU (CUDA) for OpenCV DNN inference.")
            except Exception:
                cv_sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
                cv_sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                print("CUDA failed to initialize. Falling back to CPU.")
        else:
            cv_sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
            cv_sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            print("Using CPU for OpenCV DNN inference.")
            
    # 3. Process images
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    
    for img_path in input_images:
        print(f"\nProcessing: {os.path.basename(img_path)}...")
        
        # Load image
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"Failed to read image: {img_path}")
            continue
            
        h_orig, w_orig = img_bgr.shape[:2]
        
        # Enhance using selected model
        if is_custom:
            # Custom PyTorch models expect RGB normalized tensors
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            if model_type == "custom_sr":
                # SRCNN expects the input to be pre-scaled to target size using bicubic
                img_scaled = cv2.resize(img_rgb, (w_orig * args.scale, h_orig * args.scale), interpolation=cv2.INTER_CUBIC)
                input_tensor = torch.from_numpy(img_scaled.transpose(2, 0, 1)).float() / 255.0
            else: # custom_deblur (DeblurUNet)
                # Keep original dimensions, but pad to multiple of 16 for UNet down/upsampling
                input_tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float() / 255.0
                
            input_tensor = input_tensor.unsqueeze(0).to(device) # Add batch dimension -> [1, C, H, W]
            
            # Apply padding if U-Net
            if model_type == "custom_deblur":
                pad_h = (16 - h_orig % 16) % 16
                pad_w = (16 - w_orig % 16) % 16
                if pad_h > 0 or pad_w > 0:
                    input_tensor = torch.nn.functional.pad(input_tensor, (0, pad_w, 0, pad_h), mode='reflect')
            
            with torch.no_grad():
                output_tensor = custom_model(input_tensor)
                
            # Crop padding back if U-Net
            if model_type == "custom_deblur" and (pad_h > 0 or pad_w > 0):
                output_tensor = output_tensor[:, :, :h_orig, :w_orig]
                
            # Convert back to OpenCV BGR
            output_np = output_tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            output_np = np.clip(output_np * 255.0, 0, 255).astype(np.uint8)
            enhanced_img = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
        else:
            # OpenCV pre-trained super-resolution
            try:
                enhanced_img = cv_sr.upsample(img_bgr)
            except cv2.error as e:
                if "CUDA" in str(e):
                    print("OpenCV CUDA execution failed. Falling back to CPU...")
                    cv_sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
                    cv_sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    enhanced_img = cv_sr.upsample(img_bgr)
                else:
                    raise e
            
        # Determine output filename
        if len(input_images) > 1:
            # Batch mode: append _enhanced to base filename in output directory
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(args.output, f"{base_name}_enhanced.png")
            compare_path = os.path.join(args.output, f"{base_name}_compare.png")
        else:
            # Single file mode
            out_path = args.output
            compare_path = os.path.join(os.path.dirname(args.output), f"{os.path.splitext(os.path.basename(args.output))[0]}_compare.png")
            
        # Save enhanced image
        cv2.imwrite(out_path, enhanced_img)
        print(f"Saved enhanced image to: {out_path}")
        
        # 4. Optional: Calculate Metrics
        gt_img = None
        if args.ground_truth:
            gt_img = cv2.imread(args.ground_truth)
            if gt_img is not None:
                # Calculate metrics before and after enhancement
                # For SR, ground truth is compared to enhanced image. Low-res input is resized to match.
                psnr_before = calculate_psnr(gt_img, img_bgr)
                ssim_before = calculate_ssim(gt_img, img_bgr)
                
                psnr_after = calculate_psnr(gt_img, enhanced_img)
                ssim_after = calculate_ssim(gt_img, enhanced_img)
                
                print("\n=== Quality Metrics Improvement ===")
                print(f"PSNR: {psnr_before:.2f} dB -> {psnr_after:.2f} dB (Change: {psnr_after - psnr_before:+.2f} dB)")
                print(f"SSIM: {ssim_before:.4f} -> {ssim_after:.4f} (Change: {ssim_after - ssim_before:+.4f})")
                print("====================================")
            else:
                print(f"Could not load ground truth image: {args.ground_truth}")
                
        # 5. Optional: Visual Comparison
        if args.show_diff:
            # Create a side-by-side comparison
            # Make sure input image matches output dimensions for concatenation
            h_out, w_out = enhanced_img.shape[:2]
            input_resized = cv2.resize(img_bgr, (w_out, h_out), interpolation=cv2.INTER_CUBIC)
            
            # Label the images
            # Red text, bottom-left of each panel
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.5, h_out / 800)
            thickness = max(1, int(h_out / 400))
            
            cv2.putText(input_resized, "Original (Blurry/Low-Res)", (15, h_out - 20), font, font_scale, (0, 0, 255), thickness, cv2.LINE_AA)
            cv2.putText(enhanced_img, f"Enhanced ({args.model.upper()})", (15, h_out - 20), font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA)
            
            panels = [input_resized, enhanced_img]
            
            if gt_img is not None:
                gt_resized = cv2.resize(gt_img, (w_out, h_out), interpolation=cv2.INTER_CUBIC)
                cv2.putText(gt_resized, "Ground Truth (Sharp)", (15, h_out - 20), font, font_scale, (255, 0, 0), thickness, cv2.LINE_AA)
                panels.append(gt_resized)
                
            comparison = np.hstack(panels)
            cv2.imwrite(compare_path, comparison)
            print(f"Saved side-by-side comparison to: {compare_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neural Image Enhancer CLI (Deblur & Super-Resolution)")
    parser.add_argument("--input", type=str, required=True, help="Path to input blurry image, or folder containing images")
    parser.add_argument("--output", type=str, required=True, help="Path to save the enhanced output image, or output folder for batch mode")
    parser.add_argument("--model", type=str, default="fsrcnn", 
                        choices=["edsr", "fsrcnn", "lapsrn", "espcn", "custom_deblur", "custom_sr"],
                        help="Model architecture to use for enhancement")
    parser.add_argument("--scale", type=int, default=4, choices=[2, 3, 4, 8], help="Scaling factor (2, 3, 4, 8) for super-resolution")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_deblur_model.pth", 
                        help="Path to custom model weights file (only used for custom_* models)")
    parser.add_argument("--ground_truth", type=str, default=None, help="Optional: Path to sharp ground-truth image for metrics evaluation")
    parser.add_argument("--show_diff", action="store_true", help="Save a side-by-side comparison image of original vs enhanced")
    
    args = parser.parse_args()
    
    # Auto-adjust checkpoint filename if custom SR model is selected and default is kept
    if args.model.lower() == "custom_sr" and args.checkpoint == "checkpoints/best_deblur_model.pth":
        args.checkpoint = "checkpoints/best_sr_model.pth"
        
    enhance_image(args)
