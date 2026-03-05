import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that fuses InstanceNorm, addition, and multiplication into a single kernel
    """
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        # Initialize parameters with the same names as the original model
        self.bmm = nn.Module()
        self.bmm.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bmm.bias = nn.Parameter(torch.zeros(out_features))
        self.eps = eps

    def forward(self, x, y):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Input tensor of shape (batch_size, out_features).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        # Enable TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Step 1: Linear layer (using PyTorch's efficient implementation)
        x = x @ self.bmm.weight.T + self.bmm.bias
        
        # Disable TensorFloat32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Step 2: Fused InstanceNorm + addition + multiplication
        x = cuda_extension.fused_norm_add_mul_forward(x, y, self.eps)
        
        return x
