import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Model that performs a convolution (using PyTorch's optimized implementation), adds fused biases, scales, applies sigmoid,
    and performs group normalization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Module()
        self.conv.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.conv.bias = nn.Parameter(torch.randn(out_channels))
        self.bias = nn.Parameter(torch.randn(bias_shape))  # This matches the original state dict key
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.Module()
        self.group_norm.weight = nn.Parameter(torch.ones(out_channels))
        self.group_norm.bias = nn.Parameter(torch.zeros(out_channels))
        self.num_groups = num_groups

    @torch.compile
    def forward(self, x):
        # Step 1: Convolution using PyTorch's optimized implementation with TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Calculate conv output
        conv_output = torch.conv2d(x, self.conv.weight, self.conv.bias, stride=1, padding=0, dilation=1)
        
        # Step 2: Fuse additional bias, scaling, and sigmoid
        fused_output = conv_output + self.bias
        fused_output *= self.scale
        fused_output = torch.sigmoid(fused_output)
        
        # Step 3: Group normalization using PyTorch's optimized implementation
        fused_output = torch.group_norm(fused_output, self.num_groups, 
                                       self.group_norm.weight, self.group_norm.bias)
        
        # Reshape back
        fused_output = fused_output.view(128, 32, 254, 254)
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return fused_output
