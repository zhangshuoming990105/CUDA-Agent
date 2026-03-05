import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model using custom fused kernel for all operations
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Use torch's optimized ConvTranspose with TF32, without bias
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        conv_out = torch.conv_transpose3d(
            x, 
            self.conv_transpose.weight, 
            None,  # No bias here, we'll add it in the fused kernel
            self.conv_transpose.stride, 
            self.conv_transpose.padding, 
            self.conv_transpose.output_padding, 
            self.conv_transpose.groups
        )
        
        # Use fused post-conv kernel (includes both biases)
        x = cuda_extension.fused_post_conv_forward(conv_out, self.conv_transpose.bias, self.bias)
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
