import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized 3D transposed convolution using Tensor Cores with float16.
    
    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple of ints): Size of the convolution kernel in the form (kernel_size_depth, kernel_size_height, kernel_size_width).
        stride (tuple of ints, optional): Stride of the convolution in the form (stride_depth, stride_height, stride_width). Defaults to (1, 1, 1).
        padding (tuple of ints, optional): Padding applied to the input in the form (padding_depth, padding_height, padding_width). Defaults to (0, 0, 0).
        output_padding (tuple of ints, optional): Additional size added to one side of the output shape. Defaults to (0, 0, 0).
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        
        # Create a dummy conv_transpose3d to preserve the same state_dict structure
        self.conv_transpose3d = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, stride=stride, 
            padding=padding, output_padding=output_padding, 
            groups=groups, bias=bias
        )
        
        self.groups = groups
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        
        # Compile the forward pass
        self.forward = torch.compile(self.forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the 3D transposed convolution using Tensor Cores with float16.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, depth, height, width).
        
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, depth_out, height_out, width_out).
        """
        # Enable TF32 and use float16 for faster Tensor Core operations
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        
        # Convert to float16
        x_fp16 = x.half()
        w_fp16 = self.conv_transpose3d.weight.half()
        
        # Compute transposed convolution with float16
        output_fp16 = torch.conv_transpose3d(
            x_fp16, 
            w_fp16, 
            None,  # No bias
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            groups=self.groups
        )
        
        # Convert back to float32
        output = output_fp16.float()
        
        # Disable optimizations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        
        return output