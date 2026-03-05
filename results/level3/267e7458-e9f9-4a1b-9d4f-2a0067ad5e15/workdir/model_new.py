import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, in_channels, squeeze_channels, expand1x1_channels, expand3x3_channels):
        """
        :param in_channels: Number of input channels
        :param squeeze_channels: Number of output channels for the squeeze layer
        :param expand1x1_channels: Number of output channels for the 1x1 expand layer
        :param expand3x3_channels: Number of output channels for the 3x3 expand layer
        """
        super(ModelNew, self).__init__()

        # Initialize parameters - preserve original structure for state_dict compatibility
        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)
        self.expand1x1 = nn.Conv2d(squeeze_channels, expand1x1_channels, kernel_size=1)
        self.expand3x3 = nn.Conv2d(squeeze_channels, expand3x3_channels, kernel_size=3, padding=1)

    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, in_channels, height, width)
        :return: Output tensor, shape (batch_size, expand1x1_channels + expand3x3_channels, height, width)
        """
        # Squeeze convolution + ReLU fusion (custom kernel)
        x = cuda_extension.squeeze_conv_relu_forward(
            x, self.squeeze.weight, self.squeeze.bias
        )
        
        # Expand 1x1 convolution + ReLU fusion (custom kernel)
        x1 = cuda_extension.expand1x1_conv_relu_forward(
            x, self.expand1x1.weight, self.expand1x1.bias
        )
        
        # Expand 3x3 convolution with TF32 + ReLU
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        x3_conv = cuda_extension.conv_forward(
            x, self.expand3x3.weight, self.expand3x3.bias, [1, 1], [1, 1], [1, 1]
        )
        x3 = x3_conv.clamp_min(0.0)
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Optimized Concatenation
        return cuda_extension.optimized_concat_forward([x1, x3], 1)