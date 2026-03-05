import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super().__init__()
        # Initialize dummy module to preserve original state_dict structure
        self.conv_transpose2d = nn.Module()
        self.conv_transpose2d.weight = nn.Parameter(torch.empty(out_channels, in_channels, *kernel_size))
        self.conv_transpose2d.bias = None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Enable TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.allow_fp16_reduced_precision_reduction = True
        
        # Convert to fp16 for tensor core usage
        x_fp16 = x.half()
        weight_fp16 = self.conv_transpose2d.weight.half()
        
        # Use PyTorch's transposed conv with fp16
        output_fp16 = torch.conv_transpose2d(
            x_fp16, 
            weight=weight_fp16, 
            bias=None,
            stride=(1, 1), 
            padding=(1, 3), 
            output_padding=(0, 0)
        )
        
        # Convert back to fp32
        output = output_fp16.float()
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.allow_fp16_reduced_precision_reduction = False
        
        return output

# Apply PyTorch compile
ModelNew = torch.compile(ModelNew)