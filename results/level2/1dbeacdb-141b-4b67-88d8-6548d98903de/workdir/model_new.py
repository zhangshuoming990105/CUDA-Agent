import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Model that performs a 3D convolution using cuDNN and applies fused activations and bias.
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape)) 

    @torch.compile(backend='inductor', options={'max_autotune': True, 'epilogue_fusion': True})
    def forward(self, x):
        # Use PyTorch's native implementation with TF32 enabled
        # torch.backends.cudnn.allow_tf32 = True
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Run convolution
        conv_out = torch.conv3d(x, self.conv.weight, self.conv.bias,
                               self.conv.stride, self.conv.padding,
                               self.conv.dilation)
        
        # Apply activations and bias - PyTorch should fuse these
        x = conv_out
        x = torch.relu(x)
        x = x.clamp_min(0.01 * x)  # This is equivalent to leaky_relu
        x = x * torch.erfc(-x / 1.41421356237309504880) / 2.0  # GELU
        x = torch.sigmoid(x)
        x = x + self.bias
        
        # torch.backends.cudnn.allow_tf32 = False
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return x
