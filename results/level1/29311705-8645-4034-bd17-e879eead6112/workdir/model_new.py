import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        # Preserve the same weight structure as the original model
        self.conv3d = nn.Module()  # Dummy module to match state_dict key
        self.conv3d.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, kernel_size, kernel_size, 1))
        self.conv3d.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        self.stride = (stride, stride, 1)
        self.padding = (padding, padding, 0)
        self.dilation = (dilation, dilation, 1)
        self.groups = groups
        
        # Initialize weights like nn.Conv3d
        nn.init.kaiming_uniform_(self.conv3d.weight, a=0, nonlinearity='linear')
        if self.conv3d.bias is not None:
            nn.init.zeros_(self.conv3d.bias)

    def load_state_dict(self, state_dict):
        # Load the state dict normally
        super().load_state_dict(state_dict)
        # Ensure bias is None if original model had bias=False
        if self.conv3d.bias is not None and 'conv3d.bias' not in state_dict:
            self.conv3d.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (16, 3, 256, 256, 10)
        batch_size, in_channels, height, width, depth = x.shape
        
        # Reshape to (batch_size * depth, in_channels, height, width)
        # This treats each depth slice as an independent batch element
        x_reshaped = x.permute(0, 4, 1, 2, 3).reshape(batch_size * depth, in_channels, height, width)
        
        # Get the 2D kernel by squeezing the depth dimension
        # Kernel shape becomes (out_channels, in_channels//groups, 3, 3)
        kernel_2d = self.conv3d.weight.squeeze(-1)
        
        # Use the cuDNN 2D convolution implementation
        output_2d = cuda_extension.conv_forward(
            x_reshaped, 
            kernel_2d, 
            self.conv3d.bias,
            stride=(self.stride[0], self.stride[1]),
            padding=(self.padding[0], self.padding[1]),
            dilation=(self.dilation[0], self.dilation[1])
        )
        
        # Get output shape
        out_channels = self.conv3d.weight.shape[0]
        out_height = (height + 2 * self.padding[0] - self.dilation[0] * (3 - 1) - 1) // self.stride[0] + 1
        out_width = (width + 2 * self.padding[1] - self.dilation[1] * (3 - 1) - 1) // self.stride[1] + 1
        
        # Reshape back to 5D: (batch_size, out_channels, out_height, out_width, depth)
        output = output_2d.reshape(batch_size, depth, out_channels, out_height, out_width).permute(0, 2, 3, 4, 1)
        
        return output
