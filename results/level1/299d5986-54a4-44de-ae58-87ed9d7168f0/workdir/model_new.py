import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized 2D transposed convolution using cuDNN
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.use_bias = bias
        
        # Initialize parameters to match the original model
        self.conv_transpose2d = nn.Module()
        self.conv_transpose2d.weight = nn.Parameter(torch.randn(in_channels, out_channels, kernel_size, kernel_size))
        if bias:
            self.conv_transpose2d.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use cuDNN transposed convolution
        bias = self.conv_transpose2d.bias if hasattr(self.conv_transpose2d, 'bias') else None
        return cuda_extension.conv_transpose_forward(
            x,
            self.conv_transpose2d.weight,
            bias,
            stride=[self.stride, self.stride],
            padding=[self.padding, self.padding],
            output_padding=[0, 0],  # Default for nn.ConvTranspose2d
            dilation=[self.dilation, self.dilation]
        )
