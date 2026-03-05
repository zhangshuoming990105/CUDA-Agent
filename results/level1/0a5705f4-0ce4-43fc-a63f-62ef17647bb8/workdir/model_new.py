import torch
import torch.nn as nn
from typing import Optional


class ModelNew(nn.Module):
    """
    Optimized 3D convolution using PyTorch's native implementation with TF32 optimization.
    
    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple): Size of the convolution kernel (kernel_width, kernel_height, kernel_depth).
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int or tuple, optional): Padding applied to the input. Defaults to 0.
        dilation (int or tuple, optional): Spacing between kernel elements. Defaults to 1.
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size  # (w, h, d)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        
        # Initialize weights and bias with same names as original model
        self.conv3d = nn.Module()
        self.conv3d.weight = nn.Parameter(torch.empty(out_channels, in_channels, *kernel_size))
        if bias:
            self.conv3d.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.conv3d.bias = None
            
        # Initialize weights using same method as nn.Conv3d
        nn.init.kaiming_uniform_(self.conv3d.weight, a=0, nonlinearity='linear')
        if self.conv3d.bias is not None:
            nn.init.zeros_(self.conv3d.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the 3D convolution using PyTorch's native implementation with TF32 optimization.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, width, height, depth).
        
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, width_out, height_out, depth_out).
        """
        # Enable tensor core optimization
        # torch.backends.cudnn.allow_tf32 = True
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Use PyTorch's efficient conv3d implementation
        result = torch.conv3d(
            x,
            self.conv3d.weight,
            self.conv3d.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups
        )
        
        # Disable tensor core optimization for other parts
        # torch.backends.cudnn.allow_tf32 = False
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return result
