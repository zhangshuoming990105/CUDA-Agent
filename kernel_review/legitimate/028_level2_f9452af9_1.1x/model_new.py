import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that fuses all operations (Linear bias, additional bias, Hardtanh, Mish, and GroupNorm).
    """
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super(ModelNew, self).__init__()
        # Initialize parameters with names that match the original model
        self.gemm = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(out_features))
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features)
        self.num_groups = num_groups

    def load_state_dict(self, state_dict, strict=True):
        # Map original state_dict to our parameters
        new_state_dict = {}
        for key, val in state_dict.items():
            if key == 'gemm.weight':
                new_state_dict['gemm.weight'] = val
            elif key == 'gemm.bias':
                new_state_dict['gemm.bias'] = val
            elif key == 'bias':
                new_state_dict['bias'] = val
            elif key == 'groupnorm.weight':
                new_state_dict['groupnorm.weight'] = val
            elif key == 'groupnorm.bias':
                new_state_dict['groupnorm.bias'] = val
        super().load_state_dict(new_state_dict, strict=strict)

    def forward(self, x):
        # Enable TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Step 1: Linear layer - just the matmul part (no bias)
        x = torch.matmul(x, self.gemm.weight.T)
        
        # Step 2: Fuse ALL operations - gemm bias, additional bias, hardtanh, mish, and groupnorm
        x = cuda_extension.fused_all_after_gemm_forward(x, self.gemm.bias, self.bias, 
                                                      self.groupnorm.weight, self.groupnorm.bias)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return x
