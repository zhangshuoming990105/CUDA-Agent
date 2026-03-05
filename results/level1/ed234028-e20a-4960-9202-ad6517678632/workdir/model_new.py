import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model that performs a Softplus activation with optimal compiler settings.
    """
    def __init__(self):
        super().__init__()

    @torch.compile(
        backend='inductor',
        options={
            'max_autotune': True,
            'coordinate_descent_tuning': True,
            'epilogue_fusion': True,
            'coordinate_descent_check_all_directions': True,
            'coordinate_descent_search_radius': 2
        }
    )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies optimized Softplus activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with Softplus applied, same shape as input.
        """
        # Enable TF32 for maximum performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Calculate softplus with overflow protection and fused operations
        clamped = x.clamp_max(80.0)
        exp_val = clamped.exp()
        log_val = exp_val.add(1.0).log()
        result = log_val
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return result
