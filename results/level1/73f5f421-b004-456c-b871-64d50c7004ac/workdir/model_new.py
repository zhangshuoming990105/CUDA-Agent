import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model that performs Argmax over dimension 1 using PyTorch's Tensor Core optimizations.
    """
    def __init__(self, dim: int):
        """
        Initializes the model with the dimension to perform argmax.

        Args:
            dim (int): The dimension to perform argmax over.
        """
        super(ModelNew, self).__init__()
        self.dim = dim

    @torch.compile(
        backend='inductor', 
        options={
            'max_autotune': True,
            'use_mixed_mm': True,
        }
    )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies argmax over the specified dimension to the input tensor using Tensor Core optimizations.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor with argmax applied, with the specified dimension removed.
        """
        _, argmax_indices = x.max(dim=self.dim)
        return argmax_indices
