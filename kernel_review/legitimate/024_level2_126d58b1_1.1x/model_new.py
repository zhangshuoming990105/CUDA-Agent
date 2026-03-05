import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model using cuBLAS for matmuls and custom fused bias+activation.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        # Initialize parameters with the same names as the original model
        self.linear1 = nn.Module()
        self.linear1.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.linear1.bias = nn.Parameter(torch.zeros(hidden_size))
        self.linear2 = nn.Module()
        self.linear2.weight = nn.Parameter(torch.randn(output_size, hidden_size))
        self.linear2.bias = nn.Parameter(torch.zeros(output_size))

    def forward(self, x):
        # Use TF32 for faster matrix multiplies
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # First linear layer: matmul + fused bias + sigmoid
        x = x @ self.linear1.weight.t()  # (16384, 4096)
        x = cuda_extension.bias_sigmoid_fused_forward(x, self.linear1.bias)
        
        # Second linear layer: matmul + fused bias + logsumexp
        x = x @ self.linear2.weight.t()  # (16384, 1024)
        x = cuda_extension.bias_logsumexp_fused_forward(x, self.linear2.bias)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return x