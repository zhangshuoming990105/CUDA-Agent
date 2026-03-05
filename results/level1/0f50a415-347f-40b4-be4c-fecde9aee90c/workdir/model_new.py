import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model for upper triangular matrix multiplication using TF32.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A, B):
        """
        Performs matrix multiplication for upper triangular matrices using TF32.

        Args:
            A (torch.Tensor): Upper triangular matrix of shape (N, N).
            B (torch.Tensor): Upper triangular matrix of shape (N, N).

        Returns:
            torch.Tensor: The product of A and B, also an upper triangular matrix of shape (N, N).
        """
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Compute matrix product
        C = A @ B
        
        # Extract upper triangular part
        C = C.triu(diagonal=0)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return C
