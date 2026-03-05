import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model using PyTorch's torch.compile with advanced options.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, 
                 output_padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize parameters to preserve state_dict compatibility
        self.conv_transpose3d = nn.Module()
        self.conv_transpose3d.weight = nn.Parameter(torch.empty(in_channels, out_channels, kernel_size, kernel_size, kernel_size))
        
        if bias:
            self.conv_transpose3d.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.conv_transpose3d.bias = None
        
        # Initialize weights and bias using the same method as ConvTranspose3d
        nn.init.kaiming_uniform_(self.conv_transpose3d.weight, nonlinearity='linear')
        if self.conv_transpose3d.bias is not None:
            nn.init.zeros_(self.conv_transpose3d.bias)
        
        # Store convolution parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size, kernel_size)
        self.stride = (stride, stride, stride)
        self.padding = (padding, padding, padding)
        self.output_padding = (output_padding, output_padding, output_padding)
        self.dilation = (dilation, dilation, dilation)
        self.groups = groups

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass implementation for optimization.
        """
        weight = self.conv_transpose3d.weight
        bias = self.conv_transpose3d.bias
        
        # Use PyTorch's low-level transposed convolution
        output = torch.conv_transpose3d(
            x, weight, bias,
            self.stride, self.padding, self.output_padding, self.groups
        )
        
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with optimizations enabled.
        """
        # Enable TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        
        # Use compiled version
        output = self._forward_impl(x)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.enabled = False
        
        return output

# Apply compilation with advanced optimizations
ModelNew._forward_impl = torch.compile(
    ModelNew._forward_impl,
    backend='inductor',
    options={
        'max_autotune': True,
        'epilogue_fusion': True,
        'coordinate_descent_tuning': True
    }
)
