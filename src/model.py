"""
U-Net Model Architecture for Brain Tumor Segmentation

U-Net is the gold standard for medical image segmentation.
It uses an encoder-decoder structure with skip connections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config


class DoubleConv(nn.Module):
    """
    Double convolution block: (Conv -> BN -> ReLU) x 2
    Used in both encoder and decoder paths.
    """
    
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        
        if mid_channels is None:
            mid_channels = out_channels
        
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """
    Downsampling block: MaxPool -> DoubleConv
    Used in the encoder path.
    """
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """
    Upsampling block: Upsample -> Concatenate skip -> DoubleConv
    Used in the decoder path.
    """
    
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        """
        Args:
            x1: Features from decoder (to be upsampled)
            x2: Features from encoder (skip connection)
        """
        x1 = self.up(x1)
        
        # Handle size mismatch due to padding
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # Concatenate along channel dimension
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """
    Output convolution: 1x1 convolution to produce final segmentation map.
    """
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net Architecture for Brain Tumor Segmentation
    
    Architecture:
    - Encoder (contracting path): 4 downsampling blocks
    - Bottleneck: 1024 channels
    - Decoder (expanding path): 4 upsampling blocks with skip connections
    - Output: Sigmoid activation for binary segmentation
    
    Args:
        n_channels: Number of input channels (default: 3)
        n_classes: Number of output classes (default: 1 for binary)
        bilinear: Use bilinear upsampling (True) or transposed conv (False)
    """
    
    def __init__(self, n_channels=None, n_classes=None, bilinear=True):
        super().__init__()
        
        if n_channels is None:
            n_channels = config.IN_CHANNELS
        if n_classes is None:
            n_classes = config.OUT_CHANNELS
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        # Encoder path
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        
        # Decoder path
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        
        # Output layer
        self.outc = OutConv(64, n_classes)
    
    def forward(self, x):
        # Encoder
        x1 = self.inc(x)      # 64 channels
        x2 = self.down1(x1)   # 128 channels
        x3 = self.down2(x2)   # 256 channels
        x4 = self.down3(x3)   # 512 channels
        x5 = self.down4(x4)   # 512 or 1024 channels (bottleneck)
        
        # Decoder with skip connections
        x = self.up1(x5, x4)  # 256 or 512 channels
        x = self.up2(x, x3)   # 128 or 256 channels
        x = self.up3(x, x2)   # 64 or 128 channels
        x = self.up4(x, x1)   # 64 channels
        
        # Output
        logits = self.outc(x)
        
        return torch.sigmoid(logits)
    
    def count_parameters(self):
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    print("Testing U-Net model...")
    
    model = UNet(n_channels=3, n_classes=1)
    print(f"Total parameters: {model.count_parameters():,}")
    
    # Test forward pass
    x = torch.randn(1, 3, 240, 240)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
