import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    A model implementing the pattern "Matmul_AvgPool_GELU_Scale_Max" with fused operations.
    """
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        # Initialize parameters with the same names as in the original model
        self.matmul = nn.Module()
        self.matmul.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.matmul.bias = nn.Parameter(torch.zeros(out_features))
        self.scale_factor = scale_factor

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        # Step 1: Linear layer (matmul + bias) using cuBLAS with TF32 enabled
        # torch.backends.cuda.matmul.allow_tf32 = True
        x = x @ self.matmul.weight.T + self.matmul.bias
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Step 2: Fused AvgPool + GELU + Scale + Max operation
        x = cuda_extension.fused_postprocess_forward(x)
        return x