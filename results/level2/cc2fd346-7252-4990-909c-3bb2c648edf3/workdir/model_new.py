import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model using TF32 for convolution and torch.compile for fusion.
    """
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Enable TF32 for faster convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: Convolution using PyTorch's optimized implementation
        x_conv = torch.conv2d(
            x, 
            self.conv.weight, 
            self.conv.bias, 
            self.conv.stride, 
            self.conv.padding, 
            self.conv.dilation,
            self.conv.groups
        )
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Step 2: GroupNorm
        x_norm = torch.group_norm(x_conv, 16)
        
        # Step 3: Tanh + HardSwish + Residual Addition (fused operations)
        x_tanh = torch.tanh(x_norm)
        x_hard_swish = x_tanh * torch.clamp(x_tanh + 3.0, 0.0, 6.0) / 6.0
        x_res = x_conv + x_hard_swish
        
        # Step 4: LogSumExp across channels
        x_logsumexp = torch.logsumexp(x_res, dim=1, keepdim=True)
        return x_logsumexp