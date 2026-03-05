import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # Preserve the bias parameter even though it's not used in forward

    def forward(self, x, add_input):
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: Transposed convolution WITHOUT bias
        conv_out_no_bias = torch.conv_transpose3d(x, self.conv_transpose.weight, None, 
                                                   self.conv_transpose.stride, self.conv_transpose.padding, 
                                                   self.conv_transpose.output_padding, self.conv_transpose.groups)
        
        # Step 2: Fuse bias addition, add_input addition, and hardswish calculation
        output = cuda_extension.fused_conv_bias_add_hardswish_forward(conv_out_no_bias, self.conv_transpose.bias, add_input)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output
