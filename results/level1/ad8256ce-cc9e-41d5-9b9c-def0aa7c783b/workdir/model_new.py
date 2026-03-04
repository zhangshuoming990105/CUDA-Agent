import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model that uses PyTorch's built-in operations.
    """

    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Create input for cumulative sum by prepending zeros
        zeros = torch.zeros((x.size(0), 1), dtype=x.dtype, device=x.device)
        x_with_zeros = torch.cat((zeros, x), dim=1)
        
        # Compute cumulative sum
        cumulative = x_with_zeros.cumsum(dim=1)
        
        # Slice off last row to match output shape
        return cumulative[:-1]
