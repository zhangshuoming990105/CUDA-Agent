import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using custom transposed convolution and fully fused operations
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps)

    def forward(self, x):
        # Step 1: Custom Transposed Convolution
        x = cuda_extension.custom_transposed_conv3d_forward(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias
        )
        
        # Step 2: Fused Swish + Group Norm + HardSwish
        x = cuda_extension.fused_swish_groupnorm_hardswish_forward(
            x,
            self.group_norm.weight,
            self.group_norm.bias
        )
        
        return x
