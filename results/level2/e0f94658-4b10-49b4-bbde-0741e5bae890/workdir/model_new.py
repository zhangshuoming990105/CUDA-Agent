
import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model using cuDNN for convolution (with TF32) and fused kernel for max pooling + log sum exp + ReLU.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        # Initialize parameters to match original model
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, in_channels, depth, height, width)
        Returns:
            Output tensor of shape (batch_size, out_channels, depth', height', width')
        """
        # Enable TF32 for faster convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use cuDNN for 3D convolution
        x = cuda_extension.conv_forward(
            x, 
            self.conv.weight, 
            self.conv.bias, 
            list(self.conv.stride), 
            list(self.conv.padding), 
            list(self.conv.dilation)
        )
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Use fused kernel for max pooling, log sum exp, and ReLU
        x = cuda_extension.fused_maxpool_logsumexp_relu_forward(x)
        return x
