import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.linear = nn.Module()
        self.linear.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.linear.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        # Enable TF32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Use PyTorch's efficient matrix multiplication
        x = x @ self.linear.weight.T
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Use custom fused kernel for bias + mish + mish
        x = cuda_extension.fused_bias_mish_mish_forward(x, self.linear.bias)
        return x
