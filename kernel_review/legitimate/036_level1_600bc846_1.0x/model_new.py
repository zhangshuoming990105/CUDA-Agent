import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication of lower triangular matrices A and B
    and returns the lower triangular part of the result.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A, B):
        """
        Performs matrix multiplication of lower triangular matrices A and B
        and returns the lower triangular part of the result.

        Args:
            A (torch.Tensor): Lower triangular matrix of shape (N, N).
            B (torch.Tensor): Lower triangular matrix of shape (N, N).

        Returns:
            torch.Tensor: The result of matrix multiplication C of shape (N, N).
        """
        # Use TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        C = A @ B
        # torch.backends.cuda.matmul.allow_tf32 = False
        # Apply lower triangular mask
        C = cuda_extension.lower_tril_mask(C)
        return C
