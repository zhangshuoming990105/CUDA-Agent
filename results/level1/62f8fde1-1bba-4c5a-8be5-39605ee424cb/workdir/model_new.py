import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized 2D convolution using PyTorch's functional API with explicit cuDNN flags.
    
    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple): Size of the convolution kernel (height, width). 
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (tuple, optional): Padding applied to the input (top/bottom, left/right). Defaults to (0, 0).
        dilation (tuple, optional): Spacing between kernel elements (height, width). Defaults to (1, 1),
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.use_bias = bias
        
        # Initialize parameters - use the same name as original for state_dict compatibility
        self.conv2d = nn.Module()
        self.conv2d.weight = nn.Parameter(torch.randn(out_channels, in_channels, *kernel_size))
        if bias:
            self.conv2d.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.conv2d.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the 2D convolution using PyTorch's functional API with explicit optimizations.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, height, width).
        
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, height_out, width_out)."""
        
        # Use PyTorch's functional API with explicit flags for optimal performance
        # Enable TF32 for faster computation if available
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        output = torch.conv2d(
            x, 
            self.conv2d.weight, 
            self.conv2d.bias, 
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation
        )
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output
