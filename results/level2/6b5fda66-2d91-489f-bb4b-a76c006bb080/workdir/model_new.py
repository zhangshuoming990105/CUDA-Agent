import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize parameters to match original model
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: Convolution using cuDNN
        x = cuda_extension.conv_forward(x, self.conv.weight, self.conv.bias,
                                        list(self.conv.stride), list(self.conv.padding),
                                        list(self.conv.dilation))
        # Step 2: Optimized Fused ReLU + HardSwish
        x = cuda_extension.fused_relu_hardswish_optimized_forward(x)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
