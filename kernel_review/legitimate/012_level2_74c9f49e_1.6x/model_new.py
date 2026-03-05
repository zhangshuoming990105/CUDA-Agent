import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize parameters with the same names as in the original model
        self.matmul = nn.Module()
        self.matmul.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.matmul.bias = nn.Parameter(torch.zeros(out_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.Module()
        self.group_norm.weight = nn.Parameter(torch.ones(out_features))
        self.group_norm.bias = nn.Parameter(torch.zeros(out_features))
        self.num_groups = num_groups

    def forward(self, x):
        # Enable TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Step 1: Matrix multiplication using PyTorch's optimized implementation with TF32
        x = x @ self.matmul.weight.t() + self.matmul.bias
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Step 2: Fused swish, bias addition, and group norm
        x = cuda_extension.fused_swish_add_bias_group_norm_forward(
            x, self.bias, self.group_norm.weight, self.group_norm.bias, self.num_groups
        )
        
        return x
