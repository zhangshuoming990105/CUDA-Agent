import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Module()
        self.conv.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.conv.bias = nn.Parameter(torch.zeros(out_channels))

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Enable TF32 for better performance on supported GPUs
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use native convolution
        x = torch.conv2d(x, self.conv.weight, self.conv.bias, stride=1, padding=0, dilation=1)
        
        # Apply manual GELU
        cdf = 0.5 * (1.0 + torch.erf(x / 1.41421356237309504880))
        x = x * cdf
        
        # Global average pooling
        x = x.mean(dim=(2, 3))
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
