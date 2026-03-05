import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized 2D transposed convolution using PyTorch's functional API with channel splitting.
    
    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple): Size of the convolution kernel (height, width).
        stride (tuple, optional): Stride of the convolution (height, width). Defaults to (1, 1).
        padding (tuple, optional): Padding applied to the input (height, width). Defaults to (0, 0).
        dilation (tuple, optional): Spacing between kernel elements (height, width). Defaults to (1, 1).
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize parameters with correct shape (account for groups)
        self.conv_transpose2d = nn.Module()
        self.conv_transpose2d.weight = nn.Parameter(torch.empty((in_channels, out_channels // groups, kernel_size[0], kernel_size[1])))
        if bias:
            self.conv_transpose2d.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.conv_transpose2d.bias = None
        
        # Store parameters for forward pass
        self.stride = tuple(stride)
        self.padding = tuple(padding)
        self.output_padding = (0, 0)  # Default for ConvTranspose2d
        self.dilation = tuple(dilation)
        self.groups = groups
        
        # Initialize weights
        nn.init.kaiming_uniform_(self.conv_transpose2d.weight, nonlinearity='linear')
        if self.conv_transpose2d.bias is not None:
            nn.init.zeros_(self.conv_transpose2d.bias)

    @torch.compile(backend='inductor', options={
        'max_autotune': True,
        'use_mixed_mm': True,
        'coordinate_descent_tuning': True
    })
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the 2D transposed convolution by splitting into smaller group operations.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, height, width).
            
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, height_out, width_out).
        """
        # Enable TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Split input and weight into groups
        x_groups = x.chunk(self.groups, dim=1)
        w_groups = self.conv_transpose2d.weight.chunk(self.groups, dim=0)
        
        outputs = []
        
        for x_group, w_group in zip(x_groups, w_groups):
            # Calculate output for each group
            out_group = torch.conv_transpose2d(
                x_group, w_group, None,
                stride=self.stride, padding=self.padding,
                output_padding=self.output_padding, groups=1,
                dilation=self.dilation
            )
            outputs.append(out_group)
        
        # Concatenate outputs
        output = torch.cat(outputs, dim=1)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return output
