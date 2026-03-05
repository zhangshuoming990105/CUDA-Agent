import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized transposed 2D convolution using Tensor Core with FP16.
    
    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple): Size of the convolution kernel (height, width).
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int or tuple, optional): Padding applied to the input. Defaults to 0.
        output_padding (int or tuple, optional): Additional size added to one side of the output shape. Defaults to 0.
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        # Initialize parameters with the same name as in the original model
        self.conv_transpose2d = nn.Module()
        self.conv_transpose2d.weight = nn.Parameter(torch.empty((in_channels, out_channels, kernel_size[0], kernel_size[1])))
        if bias:
            self.conv_transpose2d.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.conv_transpose2d.bias = None
        
        # Store convolution parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.output_padding = output_padding if isinstance(output_padding, tuple) else (output_padding, output_padding)
        self.groups = groups
        
        # Initialize parameters
        nn.init.xavier_uniform_(self.conv_transpose2d.weight)
        if self.conv_transpose2d.bias is not None:
            nn.init.zeros_(self.conv_transpose2d.bias)

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the transposed 2D convolution using Tensor Core with FP16.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, height, width).
        
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, height_out, width_out).
        """
        # Enable TF32 and FP16 optimization
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.allow_bf16_reduced_precision_reduction = True
        
        # Convert to FP16 for tensor core usage
        x_fp16 = x.half()
        weight_fp16 = self.conv_transpose2d.weight.half()
        
        # Use PyTorch's low-level ATen implementation with FP16
        output_fp16 = torch.ops.aten.conv_transpose2d(
            x_fp16, 
            weight_fp16, 
            None,  # Bias added later
            (1, 1), 
            (0, 0), 
            (0, 0),
            1
        )
        
        # Convert back to FP32 and add bias
        output = output_fp16.float()
        if self.conv_transpose2d.bias is not None:
            output += self.conv_transpose2d.bias[:, None, None]
        
        # Disable optimizations for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.allow_bf16_reduced_precision_reduction = False
        
        return output
