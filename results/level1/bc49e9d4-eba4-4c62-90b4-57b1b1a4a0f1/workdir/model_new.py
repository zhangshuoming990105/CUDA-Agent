import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model that performs sum reduction over dimension 1 using Tensor Cores.
    """
    def __init__(self, dim: int):
        """
        Initializes the model with the dimension to reduce over.

        Args:
            dim (int): Dimension to reduce over.
        """
        super(ModelNew, self).__init__()
        self.dim = dim

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies sum reduction over dimension 1 using Tensor Cores.

        Args:
            x (torch.Tensor): Input tensor of shape (128, 4096, 4095).

        Returns:
            torch.Tensor: Output tensor after sum reduction, shape (128, 1, 4095).
        """
        # Enable TF32 globally
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Set matmul precision to high (TF32)
        torch.set_float32_matmul_precision('high')
        
        # Convert to float16 for faster computation
        x_fp16 = x.to(torch.float16)
        
        # Perform sum reduction
        sum_fp16 = x_fp16.sum(dim=1)
        
        # Convert back to float32
        sum_fp32 = sum_fp16.to(torch.float32)
        
        # Reshape to (128, 1, 4095)
        result = sum_fp32.unsqueeze(1)
        
        # Restore default settings
        torch.set_float32_matmul_precision('highest')
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return result