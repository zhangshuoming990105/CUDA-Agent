import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Model that performs matrix multiplication and fused post operations with TF32.
    """
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super(ModelNew, self).__init__()
        self.linear = nn.Module()
        self.linear.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.linear.bias = nn.Parameter(torch.zeros(out_features))
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        # Enable TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Matrix multiplication
        gemm_out = x @ self.linear.weight.t()
        
        # Fused post operations
        output = cuda_extension.fused_post_linear_forward(gemm_out, self.linear.bias)
        
        # Disable TensorFloat32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return output
