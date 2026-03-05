import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that uses cuBLAS with TF32 for matrix multiplication with bias, and custom kernel for LogSumExp + Activations
    """
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        # Initialize parameters - use the same names as original model for state_dict compatibility
        self.linear = nn.Module()
        self.linear.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.linear.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x):
        # Enable TF32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: Matrix multiplication with bias using cuBLAS with TF32
        linear_out = torch.addmm(self.linear.bias, x, self.linear.weight.T)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Step 2: LogSumExp + Activations using custom kernel
        x = cuda_extension.logsumexp_activation_forward(linear_out)
        
        return x
