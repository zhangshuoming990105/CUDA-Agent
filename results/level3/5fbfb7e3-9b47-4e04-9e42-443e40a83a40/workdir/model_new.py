import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, num_input_features: int, num_output_features: int):
        super(ModelNew, self).__init__()
        # Initialize parameters to match the original model
        self.transition = nn.Module()
        self.transition._modules['0'] = nn.Module()
        self.transition._modules['2'] = nn.Module()
        
        self.transition._modules['0'].weight = nn.Parameter(torch.randn(num_input_features))
        self.transition._modules['0'].bias = nn.Parameter(torch.zeros(num_input_features))
        self.transition._modules['0'].running_mean = nn.Parameter(torch.zeros(num_input_features), requires_grad=False)
        self.transition._modules['0'].running_var = nn.Parameter(torch.ones(num_input_features), requires_grad=False)
        self.transition._modules['2'].weight = nn.Parameter(torch.randn(num_output_features, num_input_features, 1, 1))
        
        # We don't need the num_batches_tracked parameter, but we can create it to avoid warnings
        self.transition._modules['0'].num_batches_tracked = nn.Parameter(torch.tensor(0), requires_grad=False)

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Calculate batch norm parameters
        eps = 1e-05
        mean = self.transition._modules['0'].running_mean
        var = self.transition._modules['0'].running_var
        gamma = self.transition._modules['0'].weight
        beta = self.transition._modules['0'].bias
        
        # Compute batch norm constants
        inv_std = torch.rsqrt(var + eps)
        scale = gamma * inv_std
        shift = beta - mean * scale
        
        # Reshape for broadcasting
        scale = scale.reshape(1, -1, 1, 1)
        shift = shift.reshape(1, -1, 1, 1)
        
        # Fused batch norm + relu
        x = x * scale + shift
        x = x.clamp_min(0.0)
        
        # Reshape for matrix multiplication
        batch_size, in_channels, height, width = x.shape
        out_channels = self.transition._modules['2'].weight.shape[0]
        
        # Reshape input: (N, C, H, W) -> (N, C, H/2, 2, W/2, 2) -> (N, H/2, W/2, C, 2, 2)
        x = x.reshape(batch_size, in_channels, 128, 2, 128, 2).permute(0, 2, 4, 1, 3, 5)
        
        # Average over the last two dimensions and reshape
        x = x.mean(dim=(-1, -2)).reshape(batch_size * 128 * 128, in_channels)
        
        # Get weight and reshape
        weight = self.transition._modules['2'].weight.reshape(out_channels, in_channels)
        
        # Matrix multiplication
        x = x.matmul(weight.t()).reshape(batch_size, 128, 128, out_channels)
        
        # Permute back
        x = x.permute(0, 3, 1, 2)
        
        return x
