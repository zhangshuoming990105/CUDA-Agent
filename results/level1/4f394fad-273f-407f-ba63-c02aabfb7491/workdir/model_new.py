import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model using cuDNN with TF32 and kernel fusion
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        
        # Initialize parameters to match original model
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.bias = None
            
        # Initialize parameters
        nn.init.kaiming_uniform_(self.weight, nonlinearity='linear')
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def load_state_dict(self, state_dict, strict=True):
        # Adjust for different parameter names
        new_state_dict = {}
        for k, v in state_dict.items():
            if k == 'conv2d.weight':
                new_state_dict['weight'] = v
            elif k == 'conv2d.bias':
                new_state_dict['bias'] = v
            else:
                new_state_dict[k] = v
        super().load_state_dict(new_state_dict, strict)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the 2D convolution using cuDNN with TF32
        """
        # Enable TF32 globally for this convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Convert strides, padding, dilation to lists for C++ interface
        stride_list = list(self.stride)
        padding_list = list(self.padding)
        dilation_list = list(self.dilation)
        
        # Call custom cuDNN convolution
        if self.bias is not None:
            output = cuda_extension.conv_forward(x, self.weight, self.bias, stride_list, padding_list, dilation_list)
        else:
            output = cuda_extension.conv_forward(x, self.weight, None, stride_list, padding_list, dilation_list)
            
        # Disable TF32 globally
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output
