import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that fuses all operations (GEMM + bias + scale + batch norm) into fewer kernels.
    """
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        # Enable TF32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Use fused GEMM + bias
        weight = self.gemm.weight
        bias = self.gemm.bias
        x = torch.addmm(bias, x, weight.T)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Use fused kernel for scale + batch norm
        x = cuda_extension.fused_post_gemm_forward(x, self.scale, 
                                                  self.bn.weight, self.bn.bias,
                                                  self.bn.running_mean, self.bn.running_var,
                                                  self.bn.eps)
        return x