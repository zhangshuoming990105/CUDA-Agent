import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model that uses PyTorch's TF32 transposed convolution, applies softmax, then fused bias+scaling+sigmoid.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # (out_channels, 1, 1)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Enable TF32 for the transposed convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: Transposed convolution using PyTorch (with TF32)
        x = torch.conv_transpose2d(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias,
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
            self.conv_transpose.groups
        )
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Step 2: Softmax along dim=1
        x = torch.softmax(x, dim=1)
        
        # Step 3-5: Fused bias addition + scaling + sigmoid
        x = cuda_extension.fused_bias_scale_sigmoid_forward(x, self.bias, self.scaling_factor)
        return x