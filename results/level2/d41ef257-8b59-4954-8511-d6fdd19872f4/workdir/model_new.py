import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model using PyTorch Automatic Mixed Precision (AMP)
    """
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)  # Keep for state_dict
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Enable Automatic Mixed Precision
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            # Use PyTorch's optimized convolution with AMP
            x = torch.conv3d(x, self.conv.weight, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation)
            
            # Fused operations
            x = x.clamp_min(0) + 0.2 * x.clamp_max(0)  # LeakyReLU
            x = x + self.sum_tensor
            x = x.clamp(-1.0, 1.0)
            
            # Manual Gelu
            cdf = 0.5 * (1.0 + torch.erf(x / 1.41421356237309504880))
            x = x * cdf
        
        # Convert back to FP32
        x = x.to(torch.float32)
        
        return x
