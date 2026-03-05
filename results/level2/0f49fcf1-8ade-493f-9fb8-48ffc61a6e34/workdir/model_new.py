import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using PyTorch's transposed convolution with TF32 and a fused postprocess kernel
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))  # Broadcastable bias over channels
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Enable TF32 for transposed convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: Transposed convolution using PyTorch's optimized implementation
        x = torch.conv_transpose3d(x, self.conv_transpose.weight, bias=None,
                                  stride=self.conv_transpose.stride,
                                  padding=self.conv_transpose.padding,
                                  output_padding=self.conv_transpose.output_padding)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Step 2: Fused postprocess kernel
        x = cuda_extension.fused_postprocess_optimized_forward(x, self.conv_transpose.bias, self.bias, self.scaling_factor)
        
        return x
