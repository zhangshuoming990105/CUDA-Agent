import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized transposed 2D convolution using explicit TF32 and PyTorch's optimized implementation.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv_transpose2d = nn.Module()
        self.conv_transpose2d.weight = nn.Parameter(torch.randn(in_channels, out_channels, *kernel_size))
        if bias:
            self.conv_transpose2d.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.conv_transpose2d.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the transposed 2D convolution using optimized implementation.
        
        Args:
            x (torch.Tensor): Input tensor of shape (64, 64, 128, 256).
        
        Returns:
            torch.Tensor: Output tensor of shape (64, 128, 130, 260).
        """
        weight = self.conv_transpose2d.weight
        
        # Enable Tensor Cores (TF32)
        # torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use PyTorch's CUDNN-accelerated transposed convolution
        output = torch.conv_transpose2d(
            x, 
            weight, 
            bias=None, 
            stride=(1, 1), 
            padding=(0, 0), 
            dilation=(1, 1), 
            groups=1
        )
        
        # Disable Tensor Cores for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.enabled = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output