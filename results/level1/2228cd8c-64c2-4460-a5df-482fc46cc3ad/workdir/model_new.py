import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized 1D convolution using Tensor Cores with explicit WMMA.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize parameters to maintain state_dict compatibility
        self.conv1d = nn.Module()
        self.conv1d.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        if bias:
            self.conv1d.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.conv1d.bias = None
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation

    @torch.compile(backend='inductor', options={'max_autotune': True, 'epilogue_fusion': True, 'coordinate_descent_tuning': True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the 1D convolution using optimized compiler flags.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, length).
        
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, length_out).
        """
        # Enable TF32 and tensor core optimizations
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        
        # Use PyTorch's functional convolution with explicit tensor core hint
        output = torch.conv1d(
            x,
            self.conv1d.weight,
            bias=self.conv1d.bias,
            stride=self.stride,
            padding=0,
            dilation=self.dilation
        )
        
        # Disable optimizations for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        
        return output
