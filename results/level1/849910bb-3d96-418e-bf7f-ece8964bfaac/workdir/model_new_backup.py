import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized transposed 1D convolution using cuDNN.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize parameters to match original model
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get parameters from the original ConvTranspose1d layer
        weight = self.conv1d_transpose.weight  # Shape: (C_in, C_out, K)
        bias = self.conv1d_transpose.bias
        stride = [self.conv1d_transpose.stride[0]]
        padding = [self.conv1d_transpose.padding[0]]
        output_padding = [self.conv1d_transpose.output_padding[0]]
        dilation = [self.conv1d_transpose.dilation[0]]
        
        # Expand to 4D for cuDNN compatibility
        x_4d = x.unsqueeze(-2)  # Shape: (N, C_in, 1, L_in)
        weight_4d = weight.unsqueeze(-2)  # Shape: (C_in, C_out, 1, K)
        
        # Use cuDNN implementation with 4D parameters
        output_4d = cuda_extension.conv_transpose_forward(
            x_4d,
            weight_4d,
            bias,
            [1, stride[0]],  # Stride for 4D: (H, W)
            [0, padding[0]],  # Padding for 4D: (H, W)
            [0, output_padding[0]],  # Output padding for 4D: (H, W)
            [1, dilation[0]]  # Dilation for 4D: (H, W)
        )
        
        # Squeeze back to 3D
        return output_4d.squeeze(-2)
