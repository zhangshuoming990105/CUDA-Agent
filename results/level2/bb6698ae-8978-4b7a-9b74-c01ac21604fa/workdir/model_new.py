import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using cuDNN for convolution and fused kernel for tanh, scaling, bias addition, and max pooling.
    """
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        # Initialize parameters with the same names as in the original model for state_dict compatibility
        self.conv = nn.Module()
        self.conv.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.conv.bias = nn.Parameter(torch.randn(out_channels))
        self.bias = nn.Parameter(torch.randn(bias_shape))  # This matches the original model's bias name
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Use cuDNN for convolution
        conv_out = cuda_extension.conv_forward(
            x, 
            self.conv.weight, 
            self.conv.bias, 
            stride=[1, 1],  # Default for nn.Conv2d
            padding=[0, 0],  # Default for nn.Conv2d
            dilation=[1, 1]  # Default for nn.Conv2d
        )

        # Use fused kernel for tanh, scaling, bias addition, and max pooling
        output = cuda_extension.fused_tanh_scale_bias_maxpool(conv_out, self.bias[..., 0, 0])

        return output