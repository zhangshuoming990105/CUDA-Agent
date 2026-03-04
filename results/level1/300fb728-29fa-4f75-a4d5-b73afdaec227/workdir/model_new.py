import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model that performs an ELU activation using torch.compile.
    """
    def __init__(self, alpha: float = 1.0):
        """
        Initializes the optimized ELU model.

        Args:
            alpha (float, optional): The alpha parameter for the ELU function. Defaults to 1.0.
        """
        super(ModelNew, self).__init__()
        self.alpha = alpha
    
    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies ELU activation to the input tensor using torch.compile optimized operations.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with ELU applied, same shape as input.
        """
        positive = x.clamp_min(0.0)
        negative = self.alpha * (x.clamp_max(0.0).exp() - 1.0)
        return positive + negative