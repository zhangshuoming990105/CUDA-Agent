import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using custom CUDA kernel for fused max pooling, sum, and scaling.
    """
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scale_factor = scale_factor

    def forward(self, x):
        # Enable TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Step 1: Matrix multiplication using cuBLAS with TF32
        x = x @ self.matmul.weight.T + self.matmul.bias
        
        # Disable TensorFloat32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Step 2: Fused max pooling, sum, and scaling using custom CUDA kernel
        x = cuda_extension.fused_max_sum_scale_forward(x, self.scale_factor)
        return x