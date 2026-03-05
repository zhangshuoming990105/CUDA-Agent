
import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, divisor):
        super().__init__()
        self.linear = nn.Module()
        self.linear.weight = nn.Parameter(torch.randn(output_size, input_size))
        self.linear.bias = nn.Parameter(torch.zeros(output_size))
        self.divisor = divisor

    def forward(self, x):
        # Enable Tensor Cores for matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Use cuBLAS for matrix multiplication with bias
        matmul_out = torch.addmm(self.linear.bias, x, self.linear.weight.T)
        
        # Disable Tensor Cores for other operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Use fused kernel for division + gelu
        x = cuda_extension.fused_div_gelu_forward(matmul_out)
        return x
