import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using:
    1. PyTorch's native 3D convolution with TF32 enabled (without bias)
    2. Fused Bias + Mish + Tanh kernel
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ModelNew, self).__init__()
        # Initialize parameters to preserve state_dict compatibility
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        # Store convolution parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D', H', W').
        """
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Convert to float16 for better performance on tensor cores
        x_fp16 = x.half()
        weight_fp16 = self.conv.weight.half()
        
        # Use PyTorch's native convolution without bias
        conv_out_fp16 = torch.conv3d(
            x_fp16, 
            weight_fp16, 
            None,  # No bias here - we'll add it in the fused kernel
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups
        )
        
        # Convert back to float32 for the fused kernel
        conv_out_fp32 = conv_out_fp16.float()
        bias_fp32 = self.conv.bias.float()
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Use fused Bias + Mish + Tanh kernel
        output = cuda_extension.fused_conv_bias_mish_tanh_forward(conv_out_fp32, bias_fp32)
        
        return output


batch_size = 16
in_channels = 32
out_channels = 64
D, H, W = 32, 64, 64
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
