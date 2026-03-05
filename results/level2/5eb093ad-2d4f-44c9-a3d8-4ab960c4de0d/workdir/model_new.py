import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model using TF32 for matrix multiplication and custom fused kernel.
    """
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super(ModelNew, self).__init__()
        # Initialize parameters to match original model
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.negative_slope = negative_slope

    def forward(self, x):
        # Enable TF32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: Linear layer using torch.matmul with TF32
        x = x @ self.fc.weight.t() + self.fc.bias
        
        # Step 2: Group normalization using PyTorch's native implementation
        x = torch.group_norm(x, self.gn.num_groups, self.gn.weight, self.gn.bias, self.gn.eps)
        
        # Step 3: Fused leakyReLU and element-wise addition
        x = cuda_extension.fused_leakyrelu_sum_forward(x, self.negative_slope)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
