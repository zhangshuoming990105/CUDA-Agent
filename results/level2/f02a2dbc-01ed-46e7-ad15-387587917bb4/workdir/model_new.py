import torch
import torch.nn as nn

# Enable TF32 globally for better performance
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super(ModelNew, self).__init__()
        # Initialize with the same state dict keys as original
        self.linear = nn.Module()
        self.linear.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.linear.bias = nn.Parameter(torch.zeros(out_features))
        self.constant = nn.Parameter(torch.tensor(constant))

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Calculate linear layer
        linear_out = x.matmul(self.linear.weight.t()) + self.linear.bias
        
        # Fused operation: min with constant and subtract constant
        output = torch.min(linear_out, self.constant) - self.constant
        
        return output
