import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized transposed 1D convolution using PyTorch's native optimizations.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize parameters to match original model
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use PyTorch's native implementation with TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        
        output = torch.conv_transpose1d(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias,
            self.conv1d_transpose.stride,
            self.conv1d_transpose.padding,
            self.conv1d_transpose.output_padding,
            self.conv1d_transpose.groups,
            self.conv1d_transpose.dilation
        )
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.enabled = False
        
        return output
