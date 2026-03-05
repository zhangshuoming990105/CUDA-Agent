import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model that performs matrix multiplication using cuBLAS with TF32,
    and fuses sigmoid and sum operations into a single CUDA kernel.
    """
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(input_size, hidden_size)  # Keep same name for state_dict compatibility

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, input_size).

        Returns:
            Output tensor of shape (batch_size, 1).
        """
        # Enable TF32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Step 1: Matrix multiplication + bias using PyTorch's optimized implementation
        linear_out = x @ self.linear.weight.T + self.linear.bias
        
        # Disable TF32 for other operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Step 2: Fused sigmoid + sum operation
        output = cuda_extension.fused_sigmoid_sum_forward(linear_out)
        
        return output