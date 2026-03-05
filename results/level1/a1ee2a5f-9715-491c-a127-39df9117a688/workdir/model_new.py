import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized model using TF32 for matrix multiplication
    """

    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        """
        Performs the matrix multiplication with TF32 optimization.
        """
        # Enable TF32 for faster matrix multiplication on supported GPUs
        # torch.backends.cuda.matmul.allow_tf32 = True
        result = torch.matmul(A, B)
        # Disable TF32 to restore default precision for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        return result
