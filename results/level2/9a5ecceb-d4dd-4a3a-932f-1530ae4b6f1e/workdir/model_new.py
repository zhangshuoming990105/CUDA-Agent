import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Model that performs a 3D convolution using cuDNN, applies Softmax, and performs two MaxPool operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size))
        self.conv_bias = nn.Parameter(torch.zeros(out_channels))
        self.pool_kernel_size = pool_kernel_size

    def forward(self, x):
        # Step 1: Convolution using cuDNN
        stride = (1, 1, 1)
        padding = (0, 0, 0)
        dilation = (1, 1, 1)
        
        x = cuda_extension.conv_forward(x, self.conv_weight, self.conv_bias, stride, padding, dilation)
        
        # Step 2: Softmax on dim=1
        x = x.softmax(dim=1)
        
        # Step 3: First max pooling using custom kernel
        x = cuda_extension.maxpool3d_first_forward(x)
        
        # Step 4: Second max pooling using custom kernel
        x = cuda_extension.maxpool3d_forward(x)
        
        return x

    def load_state_dict(self, state_dict, strict=True):
        # Load weights from old state dict format
        new_state_dict = {
            'conv_weight': state_dict['conv.weight'],
            'conv_bias': state_dict['conv.bias']
        }
        return super().load_state_dict(new_state_dict, strict)