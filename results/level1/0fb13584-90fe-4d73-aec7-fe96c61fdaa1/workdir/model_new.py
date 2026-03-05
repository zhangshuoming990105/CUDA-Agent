import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Performs a depthwise-separable 2D convolution operation.
    
    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the convolution kernel.
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int, optional): Padding applied to the input. Defaults to 0.
        dilation (int, optional): Spacing between kernel elements. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize parameters with the same name pattern as the original
        self.depthwise = nn.Module()
        self.depthwise.weight = nn.Parameter(torch.randn(in_channels, 1, kernel_size, kernel_size))
        
        self.pointwise = nn.Module() 
        self.pointwise.weight = nn.Parameter(torch.randn(out_channels, in_channels, 1, 1))
        
        if bias:
            self.depthwise.bias = nn.Parameter(torch.zeros(in_channels))
            self.pointwise.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.depthwise.bias = None
            self.pointwise.bias = None
            
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias_flag = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the depthwise-separable 2D convolution.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, height, width).
            
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, height_out, width_out).
        """
        # Enable TF32 for faster convolutions
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: Depthwise convolution
        x = torch.conv2d(x, self.depthwise.weight, bias=None, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=x.size(1))
        
        # Step 2: Pointwise convolution
        x = torch.conv2d(x, self.pointwise.weight, bias=None, stride=1, padding=0, dilation=1)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        return x
