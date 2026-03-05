
import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that performs gemm with TF32 cuBLAS and fused bias + postprocess operations.
    """
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Compute gemm without bias
        gemm_out = x.matmul(self.weight.transpose(0, 1))
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Use fused bias + postprocess kernel
        batch_size = x.shape[0]
        out_features = self.out_features
        x = cuda_extension.fused_bias_postprocess_forward(gemm_out, self.bias, batch_size, out_features)
        
        return x

    def load_state_dict(self, state_dict):
        # Remap state dict keys from "gemm.weight" to "weight" and "gemm.bias" to "bias"
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("gemm."):
                new_key = key.replace("gemm.", "")
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value
        super().load_state_dict(new_state_dict)
