import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model using custom fused kernel for bias + GELU + Softmax after Linear layer.
    """
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        # Initialize parameters with the same names as in the original model
        self.linear = nn.Module()
        self.linear.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.linear.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        # Enable TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Step 1: Compute matrix multiplication using PyTorch's optimized implementation
        # This should use cuBLAS under the hood with TF32
        matmul_out = x @ self.linear.weight.transpose(0, 1)
        
        # Step 2: Apply fused bias + GELU + Softmax using custom CUDA kernel
        x = cuda_extension.fused_bias_gelu_softmax_forward(matmul_out, self.linear.bias)
        
        # Disable TensorFloat32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        return x

batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]