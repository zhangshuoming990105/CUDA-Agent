import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model that performs a Tanh activation using PyTorch's best optimizations for H20.
    """
    def __init__(self):
        super().__init__()

    @torch.compile(
        backend='inductor', 
        options={
            'max_autotune': True,
            'epilogue_fusion': True,
            'coordinate_descent_tuning': True,
            'max_autotune_pointwise': True
        }
    )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Tanh activation to the input tensor using PyTorch's best optimizations.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with Tanh applied, same shape as input.
        """
        return x.tanh()
