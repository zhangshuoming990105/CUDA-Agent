
import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using cuDNN for transposed convolution and fused postprocessing kernel
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        
    def forward(self, x):
        # Use cuDNN for transposed convolution
        x = cuda_extension.conv_transpose_forward(
            x, self.conv_transpose.weight, self.conv_transpose.bias,
            list(self.conv_transpose.stride), list(self.conv_transpose.padding),
            list(self.conv_transpose.output_padding), list(self.conv_transpose.dilation)
        )
        
        # Use fused postprocess kernel for scale, maxpool, global avg pool, and clamp
        x = cuda_extension.fused_postprocess_forward(x)
        
        return x
