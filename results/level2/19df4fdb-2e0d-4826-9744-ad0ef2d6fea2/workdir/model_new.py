import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        
    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use PyTorch's optimized convolution
        x = torch.conv2d(x, self.conv.weight, self.conv.bias, 
                         self.conv.stride, self.conv.padding, 
                         self.conv.dilation, self.conv.groups)
        
        # Use optimized fused kernel for min + tanh + tanh
        x = cuda_extension.fused_min_tanh_optimized_forward(x)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        return x
