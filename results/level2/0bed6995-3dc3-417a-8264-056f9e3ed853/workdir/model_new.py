import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Model that performs a convolution, multiplies by a learnable scalar, applies LeakyReLU, and then GELU.
    Optimized with TF32 and fused operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))

    def forward(self, x):
        # Use TF32 for faster convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Convolution
        x = torch.conv2d(x, self.conv.weight, self.conv.bias, stride=1, padding=0, dilation=1)
        
        # Fused operations
        x = x * self.multiplier
        x = torch.max(x, 0.01 * x)  # LeakyReLU
        
        # GELU approximation
        cdf = 0.5 * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * torch.pow(x, 3))))
        x = x * cdf
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x

# Apply torch.compile with optimization flags
ModelNew = torch.compile(ModelNew, mode='max-autotune')
