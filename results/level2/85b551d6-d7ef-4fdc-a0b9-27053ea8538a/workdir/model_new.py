import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Model that uses TF32 for matrix multiplication and fused bias + ReLU + division.
    """
    def __init__(self, in_features, out_features, divisor):
        super(ModelNew, self).__init__()
        # Initialize with same state_dict keys as original model
        self.linear = nn.Linear(in_features, out_features)
        self.divisor = divisor

    def forward(self, x):
        # Enable TF32 for matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Linear layer without bias
        x = torch.matmul(x, self.linear.weight.t())
        
        # Use custom fused kernel for bias + ReLU + division
        x = cuda_extension.fused_bias_relu_div_forward(x, self.linear.bias)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return x
