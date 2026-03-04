
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model that performs masked cumulative sum using PyTorch operations.
    """

    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x, mask):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, *input_shape).
            mask (torch.Tensor): Boolean mask of the same shape as x.

        Returns:
            torch.Tensor: Cumulative sum of elements where mask is True.
        """
        return torch.cumsum(x * mask, dim=self.dim)
