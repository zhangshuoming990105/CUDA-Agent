import torch
import torch.nn as nn

@torch.compile(backend='inductor', options={
    'max_autotune': True,
    'max_autotune_pointwise': True,
    'coordinate_descent_tuning': True,
    'triton.divisible_by_16': True,
})
def tuned_gelu(x):
    """
    Tuned GELU implementation with all optimizations enabled
    """
    # Enable TF32 for better performance on Ampere+ GPUs
    # torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.use_fast_math = True
    
    # Use precomputed constants
    c1 = 0.7978845608028654  # sqrt(2/pi)
    c2 = 0.044715            # 3c1/35
    c3 = 0.5
    
    # Calculate GELU with fused operations
    x_cubed = x * x * x
    cdf_input = c1 * x + c1 * c2 * x_cubed
    tanh_val = torch.tanh(cdf_input)
    cdf = c3 * (1.0 + tanh_val)
    result = x * cdf
    
    # Disable optimizations
    # torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.use_fast_math = False
    
    return result

class ModelNew(nn.Module):
    """
    Final optimized GELU implementation using PyTorch JIT
    """
    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def forward(self, x):
        return tuned_gelu(x)
