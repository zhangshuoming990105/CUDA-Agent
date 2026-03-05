import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model that performs a HardSigmoid activation using PyTorch's compiler optimizations
    and TF32 for faster matrix operations.
    """
    def __init__(self) -> None:
        super().__init__()

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies HardSigmoid activation to the input tensor using PyTorch's compiler optimizations.

        Args:
            x (torch.Tensor): Input tensor of shape (4096, 393216).

        Returns:
            torch.Tensor: Output tensor with HardSigmoid applied, same shape as input.
        """
        # Enable TF32 for faster operations
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Hardsigmoid formula: max(0, min(1, (x + 3)/6))
        # Rewritten to use multiplication instead of division
        # and to fuse operations where possible
        x = x.add(3.0).mul(1.0/6.0).clamp_(0.0, 1.0)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x