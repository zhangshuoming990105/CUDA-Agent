import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model using cuDNN for transposed convolution and a fully fused kernel for post-convolution operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale1 = nn.Parameter(torch.tensor(scale1))
        self.scale2 = nn.Parameter(torch.tensor(scale2))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Step 1: Transposed convolution using cuDNN (without bias)
        x = cuda_extension.conv_transpose_forward(
            x, 
            self.conv_transpose.weight, 
            None,  # No bias - we'll add it in the fused kernel
            list(self.conv_transpose.stride),
            list(self.conv_transpose.padding),
            list(self.conv_transpose.output_padding),
            list(self.conv_transpose.dilation)
        )
        
        # Step 2: Fully fused operation (conv bias, scale1, avg_pool, extra bias, scale2)
        x = cuda_extension.fused_transpose_bias_scale_pool_bias_forward(
            x, 
            self.conv_transpose.bias, 
            self.bias.squeeze(), 
            self.scale1.item(), 
            self.scale2.item()
        )
        return x
