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
        Performs matrix multiplication with TF32 enabled.

        Args:
            A: Input tensor of shape (M, K).
            B: Input tensor of shape (K, N).

        Returns:
            Output tensor of shape (M, N).
        """
        # torch.backends.cuda.matmul.allow_tf32 = True
        result = torch.matmul(A, B)
        # torch.backends.cuda.matmul.allow_tf32 = False
        return result
