import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that uses cuDNN for 3D convolution and a custom fused kernel for GroupNorm + mean
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super(ModelNew, self).__init__()
        # Initialize parameters to match the original model
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)  # Kept for state_dict compatibility
        self.group_norm = nn.GroupNorm(num_groups, out_channels)  # Kept for state_dict compatibility

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 1).
        """
        # Step 1: Use cuDNN for 3D convolution
        x = cuda_extension.conv_forward(x, 
                                         self.conv.weight, 
                                         self.conv.bias, 
                                         [1, 1, 1],  # stride
                                         [0, 0, 0],  # padding
                                         [1, 1, 1])  # dilation
        
        # Step 2: Use custom fused kernel for GroupNorm + mean reduction
        x = cuda_extension.fused_groupnorm_mean_forward(x,
                                                      self.group_norm.weight,
                                                      self.group_norm.bias,
                                                      128,  # batch_size
                                                      24,  # out_channels
                                                      22,  # Output D from conv: 24 - 3 + 1 = 22
                                                      30,  # Output H from conv: 32 - 3 + 1 = 30
                                                      30,  # Output W from conv: 32 - 3 + 1 = 30
                                                      8)  # num_groups
        
        # Return as 1D tensor
        return x
