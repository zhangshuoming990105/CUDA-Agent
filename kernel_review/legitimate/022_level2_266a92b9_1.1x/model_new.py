import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.min_value = min_value
        self.divisor = divisor
        # Initialize parameters matching the original model
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Calculate ConvTranspose output using PyTorch's optimized implementation
        # This uses cuDNN and other optimizations under the hood
        conv_out = torch.conv_transpose3d(
            x, 
            self.conv_transpose.weight, 
            None,  # Don't add bias here, do it in the fused kernel
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
            self.conv_transpose.groups
        )
        
        # Use optimized fused bias + clamp + divide kernel
        output = cuda_extension.fused_bias_clamp_div_optimized_forward(conv_out, self.conv_transpose.bias, self.min_value, self.divisor)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output
