
import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using:
    1. Conv3D using cuDNN with TF32
    2. Fully fused Bias + HardSwish + GroupNorm + Mean pooling
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        # Step 1: Conv3D using cuDNN with TF32 enabled
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        conv_output = cuda_extension.conv_forward(
            x,
            self.conv.weight,
            None,  # No bias - we'll add it in the fused kernel
            list(self.conv.stride),
            list(self.conv.padding),
            list(self.conv.dilation)
        )
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Step 2: Fully fused Bias + HardSwish + GroupNorm + Mean pooling
        fused_output = cuda_extension.fully_fused_bias_hardswish_groupnorm_mean_forward(
            conv_output,
            self.conv.bias,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.eps
        )
        
        return fused_output
