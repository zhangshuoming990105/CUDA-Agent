import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model for matrix multiplication of two symmetric matrices.
    """
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        """
        Performs optimized matrix multiplication of two symmetric matrices.

        Args:
            A (torch.Tensor): Input matrix A, shape (N, N), symmetric.
            B (torch.Tensor): Input matrix B, shape (N, N), symmetric.

        Returns:
            torch.Tensor: Output matrix C, shape (N, N).
        """
        # Enable TF32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Perform matrix multiplication
        C = torch.matmul(A, B)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return C
