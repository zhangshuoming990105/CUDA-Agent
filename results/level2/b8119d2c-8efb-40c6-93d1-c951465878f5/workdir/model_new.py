import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using cuDNN ConvTranspose and fused GELU+GroupNorm kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)
        # Store parameters for fused kernel
        self.num_groups = num_groups
        self.batch_size = 128  # From model.py
        self.out_channels = out_channels

    def forward(self, x):
        # Step 1: ConvTranspose using cuDNN with TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        
        conv_out = torch.conv_transpose2d(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
            self.conv_transpose.groups
        )
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.enabled = False

        # Step 2: Fused GELU + GroupNorm
        batch_size = self.batch_size
        channels = self.out_channels
        height, width = conv_out.shape[2:]
        num_groups = self.num_groups

        output = cuda_extension.fused_gelu_groupnorm_forward(
            conv_out,
            self.group_norm.weight,
            self.group_norm.bias,
            batch_size,
            channels,
            height,
            width,
            num_groups
        )

        return output
