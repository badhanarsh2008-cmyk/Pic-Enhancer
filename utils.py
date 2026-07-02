import os
import urllib.request
from urllib.error import URLError
import cv2
import numpy as np

# Try to import scikit-image metrics, fallback to numpy if needed
try:
    from skimage.metrics import peak_signal_noise_ratio as psnr_metric
    from skimage.metrics import structural_similarity as ssim_metric
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

# Model download URLs for OpenCV dnn_superres
MODEL_URLS = {
    "edsr": {
        2: "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x2.pb",
        3: "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x3.pb",
        4: "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x4.pb"
    },
    "fsrcnn": {
        2: "https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x2.pb",
        3: "https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x3.pb",
        4: "https://github.com/Saafke/FSRCNN_Tensorflow/raw/master/models/FSRCNN_x4.pb"
    },
    "lapsrn": {
        2: "https://github.com/fannymonori/TF-LapSRN/raw/master/export/LapSRN_x2.pb",
        4: "https://github.com/fannymonori/TF-LapSRN/raw/master/export/LapSRN_x4.pb",
        8: "https://github.com/fannymonori/TF-LapSRN/raw/master/export/LapSRN_x8.pb"
    },
    "espcn": {
        2: "https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x2.pb",
        3: "https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x3.pb",
        4: "https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x4.pb"
    }
}

def download_file(url, dest_path):
    """Downloads a file from a URL to a destination path with progress printing."""
    print(f"Downloading from {url}...")
    print(f"Saving to {dest_path}...")
    
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    def reporthook(blocknum, blocksize, totalsize):
        readsofar = blocknum * blocksize
        if totalsize > 0:
            percent = readsofar * 1e2 / totalsize
            s = f"\rProgress: {percent:5.1f}% [{readsofar}/{totalsize} bytes]"
            sys.stdout.write(s)
            sys.stdout.flush()
        else:
            sys.stdout.write(f"\rRead {readsofar} bytes")
            sys.stdout.flush()
            
    import sys
    try:
        urllib.request.urlretrieve(url, dest_path, reporthook)
        print("\nDownload complete!")
        return True
    except URLError as e:
        print(f"\nError downloading file: {e}")
        return False

def get_model_path(model_name, scale, cache_dir="models"):
    """
    Ensures the requested OpenCV super-resolution model is downloaded and
    returns its local path.
    """
    model_name = model_name.lower()
    if model_name not in MODEL_URLS:
        raise ValueError(f"Unknown model: {model_name}. Supported models: {list(MODEL_URLS.keys())}")
    
    if scale not in MODEL_URLS[model_name]:
        raise ValueError(f"Scale {scale} is not supported for model '{model_name}'. Supported scales: {list(MODEL_URLS[model_name].keys())}")
        
    url = MODEL_URLS[model_name][scale]
    filename = os.path.basename(url)
    dest_path = os.path.join(cache_dir, filename)
    
    if not os.path.exists(dest_path):
        print(f"Pre-trained model {filename} not found locally.")
        success = download_file(url, dest_path)
        if not success:
            raise FileNotFoundError(f"Failed to download pre-trained model from {url}")
            
    return dest_path

def calculate_psnr(img1, img2):
    """Calculates Peak Signal-to-Noise Ratio between two images."""
    if HAS_SKIMAGE:
        # Check matching dimensions
        if img1.shape != img2.shape:
            # Resize img2 to match img1 for calculation
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        return psnr_metric(img1, img2, data_range=255)
    else:
        # Fallback manual calculation
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
        if mse == 0:
            return float('inf')
        return 20 * np.log10(255.0 / np.sqrt(mse))

def calculate_ssim(img1, img2):
    """Calculates Structural Similarity Index between two images."""
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        
    # Convert to grayscale for SSIM if multi-channel
    if len(img1.shape) == 3:
        img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    else:
        img1_gray = img1
        img2_gray = img2
        
    if HAS_SKIMAGE:
        return ssim_metric(img1_gray, img2_gray, data_range=255)
    else:
        # Simplified structural similarity metric if skimage is not installed
        mu1 = cv2.GaussianBlur(img1_gray.astype(np.float64), (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(img2_gray.astype(np.float64), (11, 11), 1.5)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = cv2.GaussianBlur(img1_gray.astype(np.float64) ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(img2_gray.astype(np.float64) ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(img1_gray.astype(np.float64) * img2_gray.astype(np.float64), (11, 11), 1.5) - mu1_mu2
        
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return np.mean(ssim_map)
