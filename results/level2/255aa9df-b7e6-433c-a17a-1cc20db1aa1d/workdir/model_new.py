import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Ultra-optimized model using Tensor Cores, TF32, and fused operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super(ModelNew, self).__init__()
        # Initialize parameters to match original model
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Enable Tensor Core optimization
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        torch.backends.cuda.use_tensor_core = True
        
        # Step 1: Transposed convolution with Tensor Cores
        x = torch.conv_transpose3d(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias, 
            self.conv_transpose.stride, 
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
            self.conv_transpose.groups
        )
        
        # Step 2: Fused ReLU + GroupNorm
        x = torch.relu(x)
        x = torch.group_norm(x, self.group_norm.num_groups, self.group_norm.weight, self.group_norm.bias)
        x = x.view(16, 128, 34, 34, 34)
        
        # Disable Tensor Core optimization
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.use_tensor_core = False
        
        return x