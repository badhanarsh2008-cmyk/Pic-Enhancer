import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    """A standard residual block with two convolutional layers and instance normalization."""
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.in1 = nn.InstanceNorm2d(channels, affine=True)
        self.relu = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.in2 = nn.InstanceNorm2d(channels, affine=True)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.in1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.in2(out)
        out += residual
        return self.relu(out)

class DoubleConv(nn.Module):
    """Two convolutional layers with instance normalization and LeakyReLU activation."""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class DeblurUNet(nn.Module):
    """
    A PyTorch U-Net architecture for image deblurring.
    It takes a blurry image and outputs a sharp image of the same dimensions.
    """
    def __init__(self, in_channels=3, out_channels=3, init_features=32):
        super(DeblurUNet, self).__init__()
        
        # Encoder (Downsampling path)
        self.enc1 = DoubleConv(in_channels, init_features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc2 = DoubleConv(init_features, init_features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc3 = DoubleConv(init_features * 2, init_features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bottleneck (Residual blocks for capturing deep features)
        self.bottleneck = nn.Sequential(
            DoubleConv(init_features * 4, init_features * 8),
            ResidualBlock(init_features * 8),
            ResidualBlock(init_features * 8),
            DoubleConv(init_features * 8, init_features * 8)
        )
        
        # Decoder (Upsampling path)
        self.upconv3 = nn.ConvTranspose2d(init_features * 8, init_features * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(init_features * 8, init_features * 4)
        
        self.upconv2 = nn.ConvTranspose2d(init_features * 4, init_features * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(init_features * 4, init_features * 2)
        
        self.upconv1 = nn.ConvTranspose2d(init_features * 2, init_features, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(init_features * 2, init_features)
        
        # Output layer - Sigmoid ensures values are in [0, 1] range
        self.out_conv = nn.Conv2d(init_features, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Encoder
        enc1_out = self.enc1(x)
        pool1_out = self.pool1(enc1_out)
        
        enc2_out = self.enc2(pool1_out)
        pool2_out = self.pool2(enc2_out)
        
        enc3_out = self.enc3(pool2_out)
        pool3_out = self.pool3(enc3_out)
        
        # Bottleneck
        bottleneck_out = self.bottleneck(pool3_out)
        
        # Decoder
        up3_out = self.upconv3(bottleneck_out)
        # Ensure dimensions match before concatenation (handles odd input shapes)
        if up3_out.shape != enc3_out.shape:
            up3_out = nn.functional.interpolate(up3_out, size=enc3_out.shape[2:], mode='bilinear', align_corners=False)
        dec3_out = self.dec3(torch.cat((up3_out, enc3_out), dim=1))
        
        up2_out = self.upconv2(dec3_out)
        if up2_out.shape != enc2_out.shape:
            up2_out = nn.functional.interpolate(up2_out, size=enc2_out.shape[2:], mode='bilinear', align_corners=False)
        dec2_out = self.dec2(torch.cat((up2_out, enc2_out), dim=1))
        
        up1_out = self.upconv1(dec2_out)
        if up1_out.shape != enc1_out.shape:
            up1_out = nn.functional.interpolate(up1_out, size=enc1_out.shape[2:], mode='bilinear', align_corners=False)
        dec1_out = self.dec1(torch.cat((up1_out, enc1_out), dim=1))
        
        # Global residual learning: add input to output (helps learn the delta/residual)
        # If input has 3 channels, add it directly.
        out = self.out_conv(dec1_out)
        # Sigmoid output
        return self.sigmoid(out)


class SRCNN(nn.Module):
    """
    Super-Resolution Convolutional Neural Network (SRCNN).
    Ref: 'Image Super-Resolution Using Deep Convolutional Networks' (Dong et al.)
    
    Expects input image to be upscaled to target size first (e.g. via Bicubic interpolation).
    """
    def __init__(self, in_channels=3, out_channels=3):
        super(SRCNN, self).__init__()
        # Patch extraction and representation
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=9, padding=4)
        self.relu1 = nn.ReLU(inplace=True)
        
        # Non-linear mapping
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, padding=2)
        self.relu2 = nn.ReLU(inplace=True)
        
        # Reconstruction
        self.conv3 = nn.Conv2d(32, out_channels, kernel_size=5, padding=2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.sigmoid(self.conv3(x))
        return x

if __name__ == "__main__":
    # Quick shape verification
    dummy_input = torch.randn(1, 3, 256, 256)
    
    deblur_model = DeblurUNet()
    deblur_output = deblur_model(dummy_input)
    print(f"DeblurUNet: Input shape {dummy_input.shape} -> Output shape {deblur_output.shape}")
    
    srcnn_model = SRCNN()
    srcnn_output = srcnn_model(dummy_input)
    print(f"SRCNN: Input shape {dummy_input.shape} -> Output shape {srcnn_output.shape}")
