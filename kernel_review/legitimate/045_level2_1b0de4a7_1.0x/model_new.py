import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that uses cuBLAS with TF32 and fused bias+ReLU kernel.
    """
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        # Use the same parameter name as the original model for state_dict compatibility
        self.gemm = nn.Module()
        self.gemm.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Enable TF32 for matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Compute matrix multiplication using cuBLAS
        x = x @ self.gemm.weight.T
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Use custom fused bias+ReLU kernel
        x = cuda_extension.fused_bias_relu_forward(x, self.bias)
        return x
