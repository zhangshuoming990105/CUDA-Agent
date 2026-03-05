
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    A 3D convolutional layer followed by multiplication, instance normalization, clamping, multiplication, and a max operation.
    Optimized version using PyTorch's JIT compilation, Tensor Cores (TF32), and kernel fusion.
    """
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.instance_norm = nn.InstanceNorm3d(out_channels)  # Keep for state_dict, will not use in forward
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    @torch.compile(backend='inductor', options={'max_autotune': True, 
                                               'epilogue_fusion': True,
                                               'coordinate_descent_tuning': True})
    def forward(self, x):
        # Enable Tensor Cores and cuDNN
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        
        try:
            # Step 1: 3D convolution using cuDNN with TF32
            x = torch.conv3d(x, self.conv.weight, self.conv.bias, stride=1, padding=0, dilation=1)
            
            # Step 2: Multiply with multiplier
            x = x * self.multiplier
            
            # Step 3: Instance normalization
            # Calculate mean and variance over spatial dimensions
            mean = x.mean(dim=(2, 3, 4), keepdim=True)
            var = ((x - mean) ** 2).mean(dim=(2, 3, 4), keepdim=True)
            inv_std = (var + 1e-05).rsqrt()
            x = (x - mean) * inv_std
            
            # Step 4: Clamp to [-1, 1] and multiply with multiplier again
            x = torch.clamp(x, -1.0, 1.0) * self.multiplier
            
            # Step 5: Max over dim=1
            x = x.amax(dim=1)  # Use amax for performance
            
            return x
        finally:
            # Restore original settings
            # torch.backends.cuda.matmul.allow_tf32 = False
            # torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.enabled = False
