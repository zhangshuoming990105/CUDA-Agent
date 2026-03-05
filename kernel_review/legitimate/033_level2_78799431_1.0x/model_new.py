import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that fully fuses operations after GEMM into a single CUDA kernel.
    """
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Module()
        self.gemm.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.gemm.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.subtract = nn.Parameter(torch.empty(out_features))
        
        # Initialize parameters
        nn.init.kaiming_uniform_(self.gemm.weight, nonlinearity='linear')
        if self.gemm.bias is not None:
            nn.init.zeros_(self.gemm.bias)
        nn.init.normal_(self.subtract)

    def forward(self, x):
        # Step 1: GEMM using cuBLAS (without bias)
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        x_gemm = x @ self.gemm.weight.T
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Step 2: Fully fused operations (bias add, subtract, mean, gelu, residual add)
        x_fused = cuda_extension.fused_all_operations_forward(x_gemm, self.gemm.bias, self.subtract, x)
        
        return x_fused
