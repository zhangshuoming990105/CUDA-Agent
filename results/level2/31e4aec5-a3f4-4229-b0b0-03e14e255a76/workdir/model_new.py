import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model using cuDNN with TF32 and optimized fused subtract mish kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Module()
        self.conv.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.conv.bias = nn.Parameter(torch.zeros(out_channels))
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        # Enable TF32 for better performance on supported GPUs
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use cuDNN for the convolution WITH bias
        conv_out = cuda_extension.conv_forward(x, self.conv.weight, self.conv.bias, [1, 1], [0, 0], [1, 1])
        # Use optimized fused kernel for two subtraction operations and mish activation
        output = cuda_extension.fused_subtract_mish_forward(conv_out, self.subtract_value_1, self.subtract_value_2)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        return output
