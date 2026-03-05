import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that uses PyTorch's cuDNN transposed convolution and fused post operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super().__init__()
        # Initialize parameters to match original model
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))

    def forward(self, x):
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use PyTorch's implementation which should use cuDNN optimally
        x = torch.conv_transpose3d(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias,
            tuple(self.conv_transpose.stride),
            tuple(self.conv_transpose.padding),
            tuple(self.conv_transpose.output_padding),
            1  # groups
        )
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Use fused kernel for post operations
        x = cuda_extension.fused_post_conv_forward(x, self.multiplier)
        
        return x