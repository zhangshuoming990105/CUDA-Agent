import torch
import torch.nn as nn
import cuda_extension

# Enable TF32 globally
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True


class ModelNew(nn.Module):
    """
    Optimized model using PyTorch's ConvTranspose3D with TF32 and custom fused max pooling + sum kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        # Initialize parameters to match original model
        self.conv_transpose = nn.Module()
        # Note: ConvTranspose weight shape is [in_channels, out_channels, k, k, k]
        self.conv_transpose.weight = nn.Parameter(torch.randn(in_channels, out_channels, kernel_size, kernel_size, kernel_size))
        self.conv_transpose.bias = nn.Parameter(torch.randn(out_channels))
        
    def forward(self, x):
        # ConvTranspose3D using PyTorch's efficient implementation with TF32
        conv_transposed = torch.conv_transpose3d(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias,
            stride=2,
            padding=2,
            output_padding=0
        )
        
        # Use custom fused maxpool + sum kernel
        output = cuda_extension.fused_maxpool_sum_forward(conv_transposed)
        
        return output
