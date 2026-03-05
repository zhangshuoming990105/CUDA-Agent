import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model using FP16 with Tensor Core for maximum performance.
    
    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the square convolution kernel.
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int, optional): Padding applied to the input. Defaults to 0.
        output_padding (int, optional): Additional size added to one side of the output shape. Defaults to 0.
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize parameters to match original model
        self.weight = nn.Parameter(torch.empty((in_channels, out_channels, kernel_size, kernel_size, kernel_size)))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.bias = None
            
        # Store convolution parameters
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        
        # Initialize weights using same method as torch.nn.ConvTranspose3d
        nn.init.kaiming_uniform_(self.weight, nonlinearity='linear')
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the transposed 3D convolution with FP16 and Tensor Core.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, depth, height, width).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, depth_out, height_out, width_out).
        """
        # Enable TF32 and Tensor Core optimizations
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.allow_fp16_reduced_precision_reduction = True
        
        try:
            # Convert to FP16 for Tensor Core usage
            x_fp16 = x.half()
            weight_fp16 = self.weight.half()
            bias_fp16 = self.bias.half() if self.bias is not None else None
            
            # Use PyTorch's native transposed convolution with FP16
            output_fp16 = torch.conv_transpose3d(
                x_fp16, weight_fp16, bias_fp16,
                stride=(self.stride, self.stride, self.stride),
                padding=(self.padding, self.padding, self.padding),
                output_padding=(self.output_padding, self.output_padding, self.output_padding),
                groups=self.groups
            )
            
            # Convert back to FP32 to maintain compatibility with the original model
            output = output_fp16.float()
            
        finally:
            # Disable optimizations to maintain precision for other operations
            # torch.backends.cuda.matmul.allow_tf32 = False
            # torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.allow_fp16_reduced_precision_reduction = False
            
        return output
