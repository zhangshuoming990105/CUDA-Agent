import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using cuDNN for 3D convolution and custom kernel for minimum+softmax fusion.
    """
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super(ModelNew, self).__init__()
        # Initialize parameters to match original state_dict
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W)
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, H, W)
        """
        # Step 1: 3D Convolution using cuDNN
        stride = list(self.conv.stride)
        padding = list(self.conv.padding)
        dilation = list(self.conv.dilation)
        x = cuda_extension.conv_forward(x, self.conv.weight, self.conv.bias,
                                       stride, padding, dilation)
        
        # Step 2: Custom fused minimum reduction + softmax
        x = cuda_extension.fused_min_softmax_forward(x)
        return x
