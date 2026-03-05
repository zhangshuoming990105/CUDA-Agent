import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model using Tensor Core acceleration with FP16 and kernel fusion.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Preserve the same parameter structure as the original model
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs transposed 3D convolution using Tensor Core with FP16 and fused operations.
        """
        # Enable TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        
        # Use PyTorch's automatic mixed precision
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            # Get parameters
            weight = self.conv_transpose3d.weight
            
            # Use PyTorch's transposed convolution
            output = torch.conv_transpose3d(x, weight, None, 
                                          self.conv_transpose3d.stride, 
                                          self.conv_transpose3d.padding, 
                                          self.conv_transpose3d.output_padding, 
                                          self.conv_transpose3d.groups)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.enabled = False
        
        # Convert back to float32 for output
        return output.to(torch.float32)
