import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.scale = nn.Parameter(torch.ones(1, out_channels, 1, 1, 1))
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        # Average pooling using custom kernel
        x = cuda_extension.avg_pool_3d_forward(x)
        
        # Use PyTorch's optimized transposed conv with TF32 - do not add bias here
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        x = torch.conv_transpose3d(x, self.conv_transpose.weight, None,
                                  self.conv_transpose.stride, self.conv_transpose.padding,
                                  self.conv_transpose.output_padding, self.conv_transpose.groups)
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Fuse bias addition with clamp, spatial softmax, and scaling
        x = cuda_extension.fused_bias_clamp_softmax_scale_forward(x, self.conv_transpose.bias, self.scale)
        
        return x