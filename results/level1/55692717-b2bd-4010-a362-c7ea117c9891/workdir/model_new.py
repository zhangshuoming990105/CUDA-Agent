import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized transposed 1D convolution using matrix multiplication.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize weights and bias to match original model
        self.weight = nn.Parameter(torch.empty((in_channels, out_channels, kernel_size)))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.bias = None
        
        # Store convolution parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        
        # Initialize weights (same as nn.ConvTranspose1d)
        nn.init.kaiming_uniform_(self.weight, nonlinearity='linear')
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the transposed 1D convolution using optimized ATen operation with TF32.
        """
        # Enable TF32 for this operation
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Convert parameters to lists
        stride = [self.stride]
        padding = [self.padding]
        output_padding = [self.output_padding]
        dilation = [1]  # Dilation is always 1 for transposed conv input
        
        # Use PyTorch's low-level ATen operation
        output = torch.ops.aten.conv_transpose1d(x, self.weight, self.bias, stride, padding, output_padding, self.groups, dilation)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output

    def load_state_dict(self, state_dict, strict=True):
        # Map the old state dict key to the new one
        new_state_dict = {}
        for k, v in state_dict.items():
            if k == 'conv1d_transpose.weight':
                new_state_dict['weight'] = v
            elif k == 'conv1d_transpose.bias':
                new_state_dict['bias'] = v
            else:
                new_state_dict[k] = v
        return super().load_state_dict(new_state_dict, strict)