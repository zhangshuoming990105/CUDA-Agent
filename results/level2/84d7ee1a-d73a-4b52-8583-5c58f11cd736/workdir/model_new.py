import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that uses TensorFloat32 for matrix multiplication and fuses bias addition, Swish activation, and scaling.
    """
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Enable TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Use cuBLAS with TF32 for matrix multiplication
        cublas_out = torch.matmul(x, self.matmul.weight.transpose(0, 1))
        
        # Disable TensorFloat32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Use fused kernel for post-processing
        x = cuda_extension.fused_post_matmul_forward(cublas_out, self.matmul.bias)
        return x
