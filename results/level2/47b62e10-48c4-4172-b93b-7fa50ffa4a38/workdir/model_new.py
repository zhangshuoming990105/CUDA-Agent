import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super(ModelNew, self).__init__()
        # Initialize parameters with the same names as original model for state_dict compatibility
        self.conv_transpose = nn.Module()
        self.conv_transpose.weight = nn.Parameter(torch.randn(in_channels, out_channels, kernel_size, kernel_size))
        self.conv_transpose.bias = nn.Parameter(torch.zeros(out_channels))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    @torch.compile(
        backend='inductor', 
        options={
            'max_autotune': True,
            'epilogue_fusion': True,
            'coordinate_descent_tuning': True,
        }
    )
    def forward(self, x):
        # Enable TF32 for faster operations
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        
        # Step 1: ConvTranspose without bias
        x = torch.conv_transpose2d(
            x, 
            self.conv_transpose.weight, 
            None,
            (self.stride, self.stride), 
            (self.padding, self.padding), 
            (self.output_padding, self.output_padding)
        )
        
        # Reshape conv bias to match output shape for broadcasting
        conv_bias = self.conv_transpose.bias[:, None, None]
        
        # Calculate x + conv_bias - self.bias and apply tanh in one fusion
        x = x + conv_bias - self.bias
        x = torch.tanh(x)
        
        # Disable TF32 and benchmark mode
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        
        return x
