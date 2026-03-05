
import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model that uses cuDNN with TF32 and avoids NCHW to NHWC conversion.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize parameters to preserve state_dict compatibility
        self.conv = nn.Module()
        self.conv.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.conv.bias = nn.Parameter(torch.zeros(out_channels))
        # Store convolution parameters
        self.conv.stride = (1, 1)
        self.conv.padding = (0, 0)
        self.conv.dilation = (1, 1)

    def forward(self, x):
        # Enable TF32 for better performance on compatible GPUs
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        
        # Use PyTorch's functional conv2d with explicit TF32 and NCHW format
        x = torch.conv2d(
            x,
            self.conv.weight,
            bias=None,  # We'll add bias in our fused kernel
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation
        )
        
        # Apply fused bias + mish twice
        x = cuda_extension.fused_bias_mish_vectorized_forward(x, self.conv.bias)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.enabled = False
        
        return x
