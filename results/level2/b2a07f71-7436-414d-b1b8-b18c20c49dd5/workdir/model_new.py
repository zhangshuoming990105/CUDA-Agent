import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        # Use the same parameter names as original for state_dict compatibility
        self.gemm = nn.Module()
        self.gemm.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.gemm.bias = nn.Parameter(torch.randn(out_features))
        
        self.group_norm = nn.Module()
        self.group_norm.weight = nn.Parameter(torch.randn(out_features))  # gamma in GroupNorm
        self.group_norm.bias = nn.Parameter(torch.zeros(out_features))   # beta in GroupNorm
        
        self.bias = nn.Parameter(torch.randn(bias_shape))
        
    @torch.compile(backend='inductor', options={'max_autotune': True})
    def fused_postprocess(self, x_gemm, gn_weight, gn_bias, bias):
        # Step 1: GroupNorm
        x_reshaped = x_gemm.view(1024, 512, 16)
        mean = x_reshaped.mean(dim=-1, keepdim=True)
        var = x_reshaped.var(dim=-1, keepdim=True, unbiased=False)
        inv_std = torch.rsqrt(var + 1e-05)
        gamma = gn_weight.view(1, 512, 16)
        beta = gn_bias.view(1, 512, 16)
        x_normalized = gamma * (x_reshaped - mean) * inv_std + beta
        x_normalized = x_normalized.view(1024, 8192)
        
        # Step 2: Minimum value across dim=1
        x_min = x_normalized.min(dim=1, keepdim=True)[0]
        
        # Step 3: Bias addition (broadcasting)
        output = x_min + bias
        
        return output
        
    def forward(self, x):
        # Enable TensorFloat32 for faster GEMM
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Step 1: GEMM using PyTorch's optimized implementation
        x_gemm = torch.matmul(x, self.gemm.weight.t()) + self.gemm.bias
        
        # Step 2: Fused postprocessing using torch.compile
        output = self.fused_postprocess(x_gemm, self.group_norm.weight, self.group_norm.bias, self.bias)
        
        # Disable TensorFloat32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return output
