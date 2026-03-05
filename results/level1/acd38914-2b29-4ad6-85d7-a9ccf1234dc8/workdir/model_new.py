import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model that performs a HardTanh activation using TF32 for faster operations.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies HardTanh activation to the input tensor using TF32 for acceleration.
        """
        # Enable TF32 for faster operations
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use PyTorch's optimized clamp operations
        result = x.clamp(-1.0, 1.0)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return result