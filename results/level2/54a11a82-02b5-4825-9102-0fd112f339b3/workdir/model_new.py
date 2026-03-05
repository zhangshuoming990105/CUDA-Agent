import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model using PyTorch's ConvTranspose (with TF32) and fused kernel for subsequent operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize parameters to preserve state_dict compatibility
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        
        # Store convolution parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x):
        # Enable TF32 for faster ConvTranspose
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: ConvTranspose using PyTorch (with TF32)
        # Use functional API to avoid nn.Module overhead
        conv_out = torch.conv_transpose2d(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding
        )
        
        # Step 2: Fused min(dim=1), sum(dim=2), gelu, and bias addition
        fused_out = cuda_extension.fused_post_process_forward(conv_out, self.bias)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return fused_out