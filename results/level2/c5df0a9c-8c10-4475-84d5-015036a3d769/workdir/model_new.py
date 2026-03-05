
import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super().__init__()
        # Initialize parameters to match original model
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.pool_size = pool_size
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim

    def forward(self, x):
        # Enable TensorFloat32 for faster operations
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: 3D Convolution using cuDNN
        x = cuda_extension.conv_forward(x, self.conv.weight, self.conv.bias,
                                       list(self.conv.stride), list(self.conv.padding),
                                       list(self.conv.dilation))
        
        # Step 2: Division by constant
        x = x / self.divisor
        
        # Step 3: Max pooling
        x = torch.max_pool3d(x, kernel_size=self.pool_size)
        
        # Step 4: Global average pooling - output shape (128, 16, 1, 1, 1)
        x = torch.mean(x, dim=(2, 3, 4), keepdim=True)
        
        # Step 5: Add bias - broadcast from (16, 1, 1, 1) to (128, 16, 1, 1, 1)
        x = x + self.bias
        
        # Step 6: Sum along channel dimension (dim=1) - output shape (128, 1, 1, 1)
        x = torch.sum(x, dim=self.sum_dim)
        
        # Disable TensorFloat32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
