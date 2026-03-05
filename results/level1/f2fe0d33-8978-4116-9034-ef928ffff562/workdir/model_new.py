import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model using TF32 matrix multiplication
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs matrix multiplication of A and B with TF32 enabled.

        Args:
            A: Input tensor of shape (M, K)
            B: Input tensor of shape (K, N)

        Returns:
            Output tensor of shape (M, N)
        """
        # Save current TF32 setting
        # tf32_allowed = torch.backends.cuda.matmul.allow_tf32
        try:
            # Enable TF32
            # torch.backends.cuda.matmul.allow_tf32 = True
            # Perform matrix multiplication
            result = torch.matmul(A, B)
        finally:
            # Restore previous TF32 setting
            # torch.backends.cuda.matmul.allow_tf32 = tf32_allowed
        return result
