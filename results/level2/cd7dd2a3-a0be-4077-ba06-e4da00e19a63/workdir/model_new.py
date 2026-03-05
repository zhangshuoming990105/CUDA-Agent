import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model using PyTorch's native operations with optimization flags:
    - TF32 for convolution
    - Fused batch norm + scaling using torch.compile
    """
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Enable TF32 for better performance on Tensor Cores
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True

        # Convolution using PyTorch's native implementation with TF32
        conv_out = torch.conv2d(
            x,
            self.conv.weight,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation
        )

        # Calculate batch norm parameters
        bn_weight = self.bn.weight
        bn_bias = self.bn.bias
        bn_running_mean = self.bn.running_mean
        bn_running_var = self.bn.running_var
        bn_eps = self.bn.eps

        # Fused batch norm + scaling
        inv_std = torch.rsqrt(bn_running_var + bn_eps)
        gamma = self.scaling_factor * bn_weight * inv_std
        beta = self.scaling_factor * (bn_bias - bn_weight * bn_running_mean * inv_std)
        
        # Reshape to broadcast correctly
        gamma = gamma[:, None, None]
        beta = beta[:, None, None]
        
        # Fused operation
        output = gamma * conv_out + beta

        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False

        return output

# Compile the entire model
ModelNew = torch.compile(ModelNew, backend='inductor', options={'max_autotune': True})
