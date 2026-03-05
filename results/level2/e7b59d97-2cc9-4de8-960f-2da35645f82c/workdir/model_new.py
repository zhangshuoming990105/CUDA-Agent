import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model that uses PyTorch's tensor core optimized ConvTranspose and fused postprocessing
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize parameters to match the original model
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Step 1: Calculate total bias
        total_bias = self.conv_transpose.bias + self.bias.squeeze()
        
        # Step 2: Use PyTorch's tensor core optimized ConvTranspose with TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        x = torch.conv_transpose2d(
            x,
            self.conv_transpose.weight,
            total_bias,
            stride=1,
            padding=0,
            output_padding=0
        )
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Step 3: Fused postprocessing
        output = cuda_extension.fused_postprocessing_forward(x)
        
        return output