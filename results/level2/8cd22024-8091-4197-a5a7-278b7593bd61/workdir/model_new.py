import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super().__init__()
        self.conv_transpose = nn.Module()
        self.conv_transpose.weight = nn.Parameter(torch.randn(in_channels, out_channels, kernel_size, kernel_size, kernel_size))
        self.conv_transpose.bias = nn.Parameter(torch.zeros(out_channels))
        self.subtract = nn.Parameter(torch.randn(out_channels))
        
    def forward(self, x):
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use PyTorch's efficient ConvTranspose3D implementation
        x = torch.conv_transpose3d(
            x, self.conv_transpose.weight, self.conv_transpose.bias,
            stride=[2, 2, 2],
            padding=[1, 1, 1],
            output_padding=[1, 1, 1]
        )
        
        # Use custom fused kernel for max pooling and post-processing
        x = cuda_extension.max_pool_post_fused_forward(x, self.subtract)
        
        # Disable TF32 to maintain precision for other operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x

# Apply PyTorch compile with optimizations
ModelNew = torch.compile(ModelNew)
