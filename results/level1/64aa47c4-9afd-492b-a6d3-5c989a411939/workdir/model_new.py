import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Performs a 3D transposed convolution operation with square input and square kernel,
    and supports padding, dilation, and stride.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the convolution kernel (square kernel, so only one value needed).
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int, optional): Padding applied to the input. Defaults to 0.
        dilation (int, optional): Spacing between kernel elements. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        
        # Initialize parameters to match the original model's state_dict
        # ConvTranspose3d weight shape: (in_channels, out_channels, kD, kH, kW)
        self.weight = nn.Parameter(torch.randn(in_channels, out_channels, kernel_size, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        
        # Store convolution parameters
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the 3D transposed convolution using PyTorch's native implementation
        with FP16 precision for faster computation.
        """
        # Enable TF32 for faster computation
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Convert inputs to FP16
        x_fp16 = x.half()
        weight_fp16 = self.weight.half()
        bias_fp16 = self.bias.half() if self.bias is not None else None
        
        # Perform transposed convolution in FP16
        output_fp16 = torch.conv_transpose3d(x_fp16, weight_fp16, bias_fp16, 
                                            stride=(self.stride, self.stride, self.stride),
                                            padding=(self.padding, self.padding, self.padding),
                                            dilation=(self.dilation, self.dilation, self.dilation),
                                            output_padding=(0, 0, 0))
        
        # Convert output back to FP32
        output = output_fp16.float()
        
        # Disable TF32 to preserve precision for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output
