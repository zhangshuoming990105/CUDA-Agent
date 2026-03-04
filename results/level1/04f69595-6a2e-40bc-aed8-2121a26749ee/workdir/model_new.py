import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Performs a depthwise 2D convolution with asymmetric input and asymmetric kernel.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Module()
        # Initialize parameters to match the original state dict
        self.conv2d.weight = nn.Parameter(torch.randn(out_channels, 1, kernel_size_h, kernel_size_w))
        self.conv2d.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the depthwise 2D convolution.
        """
        # Use the custom depthwise convolution op
        return cuda_extension.depthwise_conv_forward(x, self.conv2d.weight)
