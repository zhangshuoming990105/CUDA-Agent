import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model using TF32 precision for Sigmoid activation.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    @torch.compile(backend='inductor', 
                  options={'max_autotune': True, 
                           'epilogue_fusion': True,
                           'coordinate_descent_tuning': True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Sigmoid activation using TF32 precision.
        """
        # Enable TF32 for this operation
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Calculate sigmoid
        exp_val = (-x).exp()
        result = 1.0 / (1.0 + exp_val)
        
        # Disable TF32 to restore default behavior
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return result

batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]

def get_init_inputs():
    return []
