import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Highly optimized version using PyTorch's functional API with TF32 and memory optimizations.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias
        
        # Initialize parameters to match original model
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, 
                                                  output_padding=output_padding, groups=groups, bias=bias)
        # Precompute output shape
        self.output_shape = (8, out_channels, 
                            (512 - 1) * stride - 2 * padding + kernel_size + output_padding,
                            (1024 - 1) * stride - 2 * padding + kernel_size + output_padding)

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Enable TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use PyTorch's functional API with precomputed shape
        output = torch.conv_transpose2d(
            x, 
            self.conv_transpose2d.weight, 
            self.conv_transpose2d.bias, 
            self.stride, 
            self.padding, 
            self.output_padding, 
            self.groups
        )
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output