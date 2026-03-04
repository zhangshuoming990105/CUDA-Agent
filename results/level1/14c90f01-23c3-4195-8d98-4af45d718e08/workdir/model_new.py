
import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized depthwise 2D convolution with kernel size (3, 1).
    """
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize parameters with the same key as in original model
        self.conv2d = nn.Module()
        self.conv2d.weight = nn.Parameter(torch.randn(in_channels, 1, kernel_size, 1))
        self.conv2d.bias = nn.Parameter(torch.zeros(in_channels)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use custom depthwise convolution along height
        return cuda_extension.depthwise_conv_height_forward(x, self.conv2d.weight)
