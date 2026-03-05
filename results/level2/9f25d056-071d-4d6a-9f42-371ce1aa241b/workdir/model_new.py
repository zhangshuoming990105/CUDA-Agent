import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model using PyTorch compile on the entire forward pass.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Enable TF32 for faster convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use PyTorch's optimized convolution
        x = torch.conv2d(
            x, self.conv.weight, self.conv.bias,
            self.conv.stride, self.conv.padding, self.conv.dilation
        )
        
        # Fuse hardswish and relu into a single operation
        x = x * torch.clamp(x + 3.0, 0.0, 6.0) / 6.0
        x = torch.relu(x)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x