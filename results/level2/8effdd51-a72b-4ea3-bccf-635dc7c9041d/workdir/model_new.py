import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using a fully fused kernel for Transposed Convolution + Bias + LogSumExp + HardSwish + Subtraction + Clamping.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize parameters to preserve state_dict compatibility
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, 1, 1, 1)) 

    def forward(self, x):
        # Fully fused operation
        x = cuda_extension.fused_all_forward(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.bias
        )
        return x
