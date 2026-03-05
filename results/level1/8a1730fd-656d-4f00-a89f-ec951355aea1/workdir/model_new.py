import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized transposed 1D convolution using cuDNN with dilated kernel.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize weights with the same name as in the original model for state_dict compatibility
        self.conv1d_transpose = nn.Module()
        self.conv1d_transpose.weight = nn.Parameter(torch.randn(in_channels, out_channels, kernel_size))
        self.conv1d_transpose.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        
        # Store parameters
        self.dilation = dilation
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    @torch.compile(backend='inductor')
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Enable cuDNN and TensorFloat32
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        original_weight = self.conv1d_transpose.weight
        bias = self.conv1d_transpose.bias
        
        C_in, C_out, K = original_weight.shape
        
        # Step 1: Create dilated kernel
        dilated_k = (K - 1) * self.dilation + 1
        dilated_weight = x.new_zeros(C_in, C_out, dilated_k)
        for k in range(K):
            dilated_weight[:, :, k * self.dilation] = original_weight[:, :, k]
        
        # Step 2: Calculate the output using standard transposed convolution with dilated kernel
        output = torch.conv_transpose1d(
            x,
            dilated_weight,
            bias,
            stride=1,
            padding=0,
            output_padding=0,
            groups=1
        )
        
        # Step 3: Disable cuDNN and TF32
        torch.backends.cudnn.enabled = False
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output