import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using fused kernel for post-conv operations and Tensor Cores for convolution.
    """
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.dropout = nn.Dropout(dropout_p)
        
        self.min_value = min_value
        self.max_value = max_value
        self.dropout_p = dropout_p

    def forward(self, x):
        # Step 1: Convolution using Tensor Cores (TF32)
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        
        x = cuda_extension.conv_forward(
            x, self.conv.weight, self.conv.bias,
            list(self.conv.stride), list(self.conv.padding), list(self.conv.dilation)
        )
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.enabled = False
        
        # Step 2: Fused group norm, min, clamp, dropout
        batch_size = x.shape[0]
        channels = x.shape[1]
        depth = x.shape[2]
        height = x.shape[3]
        width = x.shape[4]
        
        x = cuda_extension.fused_groupnorm_min_clamp_dropout_forward(
            x, self.norm.weight, self.norm.bias,
            self.norm.eps, batch_size, channels, depth, height, width,
            self.norm.num_groups, self.min_value, self.max_value, self.dropout_p
        )
        
        return x
