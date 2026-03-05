import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized 1D convolution using PyTorch's 2D convolution with TF32 and torch.compile.
    
    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the convolution kernel.
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int, optional): Padding applied to the input. Defaults to 0.
        dilation (int, optional): Spacing between kernel elements. Defaults to 1.
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.\n
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        # Create the same conv1d as in the original model
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the optimized 1D convolution using PyTorch's 2D convolution with TF32.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, length).
        
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, length_out).
        """
        # Enable TF32 for this compiled function
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use PyTorch's ATen to call the native 2D convolution
        x_4d = x.unsqueeze(2)  # (N, C, 1, L)
        weight_4d = self.conv1d.weight.unsqueeze(2)  # (O, I, 1, K)
        
        output_4d = torch.ops.aten.conv2d(
            x_4d,
            weight_4d,
            self.conv1d.bias,
            stride=(1, self.conv1d.stride[0]),
            padding=(0, self.conv1d.padding[0]),
            dilation=(1, self.conv1d.dilation[0]),
            groups=self.conv1d.groups
        )
        
        # Convert back to 3D
        output = output_4d.squeeze(2)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output
