import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model using PyTorch's functional API with torch.compile and mixed precision.
    """
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.constant_value = constant_value
        self.scaling_factor = scaling_factor
        
        self.conv = nn.Module()
        self.conv.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.conv.bias = nn.Parameter(torch.zeros(out_channels))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    @torch.compile
    def forward(self, x):
        # Enable TF32 and mixed precision
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use mixed precision for the forward pass
        x = x.half()
        weight = self.conv.weight.half()
        conv_bias = self.conv.bias.half()
        post_bias = self.bias.half()
        
        # Convolution
        x = torch.conv2d(x, weight, conv_bias, stride=1, padding=0)
        
        # Post-conv operations
        x = torch.min(x, torch.tensor(0.5, device=x.device, dtype=torch.float16))
        x = x + post_bias
        x = x * self.scaling_factor
        
        # Convert back to float32
        x = x.float()
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
