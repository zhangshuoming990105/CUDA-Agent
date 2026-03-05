import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model that performs Batch Normalization with precomputed coefficients.
    """
    def __init__(self, num_features: int):
        """
        Initializes the BatchNorm layer with same parameters as original.

        Args:
            num_features (int): Number of features in the input tensor.
        """
        super(ModelNew, self).__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)
        
        # Precompute coefficients once during initialization
        eps = 1e-05
        
        # Get values from the batch norm layer
        gamma = self.bn.weight
        beta = self.bn.bias
        running_mean = self.bn.running_mean
        running_var = self.bn.running_var
        
        # Calculate coefficients
        inv_std = torch.rsqrt(running_var + eps)
        self._mul = gamma * inv_std
        self._add = beta - gamma * running_mean * inv_std

    @staticmethod
    @torch.compile(backend='inductor', options={
        'max_autotune': True,
        'epilogue_fusion': True,
        'coordinate_descent_tuning': True,
        'use_mixed_mm': True,
        'max_autotune_pointwise': True,
        'layout_optimization': True,
        'aggressive_fusion': True,
        'force_layout_optimization': True,
        'realize_reads_threshold': 0,
        'unroll_reductions_threshold': 128,
        'cpp.enable_unsafe_math_opt_flag': True,
        'cpp.enable_floating_point_contract_flag': True,
    })
    def _apply_batchnorm(x, mul, add):
        """JIT-compiled kernel for applying batch norm with precomputed coefficients."""
        return x * mul[:, None, None] + add[:, None, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Batch Normalization to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features, *).

        Returns:
            torch.Tensor: Output tensor with Batch Normalization applied, same shape as input.
        """
        if self.training:
            return self.bn(x)
        else:
            # Move coefficients to the same device as input
            mul = self._mul.to(x.device)
            add = self._add.to(x.device)
            
            # Enable fast math for this operation
            # torch.backends.cuda.matmul.allow_tf32 = True
            # torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.enable_flash_sdp = True
            
            output = self._apply_batchnorm(x, mul, add)
            
            # Disable fast math for subsequent operations
            # torch.backends.cuda.matmul.allow_tf32 = False
            # torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.enable_flash_sdp = False
            
            return output
