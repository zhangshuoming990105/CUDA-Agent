import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Enable TF32 for faster convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True

        # Use custom cuDNN implementation for convolution
        conv_out = cuda_extension.conv_forward(x, self.conv.weight, self.conv.bias, 
                                               list(self.conv.stride), list(self.conv.padding), 
                                               list(self.conv.dilation))

        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.enabled = False

        # Use custom fused post-conv kernel
        x = cuda_extension.fused_post_conv_forward(conv_out, self.scaling_factor.squeeze(), self.bias.squeeze())
        return x
