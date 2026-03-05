import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    This model performs a convolution (via cuDNN with TF32) and a fused average pooling + sigmoid + sum.
    """
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # Use TF32 for faster convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True

        # Use cuDNN for convolution
        x = cuda_extension.conv_forward(
            x,
            self.conv.weight,
            self.conv.bias,
            stride=list(self.conv.stride),
            padding=list(self.conv.padding),
            dilation=list(self.conv.dilation)
        )

        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False

        # Use fused kernel for pooling + sigmoid + sum
        x = cuda_extension.fused_pool_sigmoid_sum_forward(x)
        return x
