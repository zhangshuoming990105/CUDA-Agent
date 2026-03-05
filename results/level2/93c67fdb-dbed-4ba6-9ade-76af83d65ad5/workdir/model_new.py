import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model using FP16 and Tensor Cores.
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize parameters to preserve state_dict compatibility
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)  # Keep for state_dict
        self.bias = nn.Parameter(torch.randn(bias_shape))  # This is the extra bias
    
    @torch.compile
    def forward(self, x):
        # Enable Tensor Cores
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        
        # Convert to FP16
        x = x.to(torch.float16)
        weight = self.conv.weight.to(torch.float16)
        conv_bias = self.conv.bias.to(torch.float16)
        extra_bias = self.bias.to(torch.float16)
        
        # Step 1: Convolution with bias
        conv_out = torch.conv2d(x, weight, conv_bias, self.conv.stride, self.conv.padding, self.conv.dilation)
        
        # Step 2: Fused Relu + extra bias
        output = torch.relu(conv_out) + extra_bias
        
        # Convert back to FP32
        output = output.to(torch.float32)
        
        # Disable Tensor Cores for other operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output
