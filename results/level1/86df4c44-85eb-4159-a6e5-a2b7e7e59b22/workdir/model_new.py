import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model using PyTorch's Inductor compiler with optimizations.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    @staticmethod
    @torch.compile(backend='inductor', options={'max_autotune': True, 'epilogue_fusion': True})
    def gelu_optimized(x):
        c1 = 0.7978845608028654
        c2 = 0.044715
        c3 = 0.5
        
        x3 = x * x * x
        cdf = c3 * (1.0 + torch.tanh(c1 * (x + c2 * x3)))
        return x * cdf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies optimized GELU activation.

        Args:
            x (torch.Tensor): Input tensor of shape (4096, 393216).

        Returns:
            torch.Tensor: Output tensor with GELU applied, same shape as input.
        """
        # Enable TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        result = self.gelu_optimized(x)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return result
