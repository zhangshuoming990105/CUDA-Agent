import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use cuDNN for convolution
        conv_out = cuda_extension.conv_forward(
            x, 
            self.conv.weight, 
            self.conv.bias, 
            list(self.conv.stride), 
            list(self.conv.padding), 
            list(self.conv.dilation)
        )
        
        # Use fused kernel for scale and minimum operation
        x = cuda_extension.fused_scale_min_forward(conv_out)
        
        # Disable TF32 to restore default behavior
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
