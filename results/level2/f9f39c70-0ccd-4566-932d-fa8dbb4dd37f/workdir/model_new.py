import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Model implementing the pattern "Gemm_Sigmoid_Scaling_ResidualAdd" with fused post-processing.
    """
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)  # Keep the same name as in the original model
        self.scaling_factor = scaling_factor

    def forward(self, x):
        """
        Forward pass of the model.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_size).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, hidden_size).
        """
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use the same weight and bias as the original model
        weight = self.gemm.weight
        bias = self.gemm.bias
        
        # Compute matmul without bias
        x = x.matmul(weight.transpose(0, 1))
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Use fused kernel for bias + sigmoid + scaling + residual
        x = cuda_extension.fused_bias_sigmoid_scaling_residual_forward(x, bias)
        return x
