import torch
import torch.nn as nn

# Create a simple test for GroupNorm
batch_size = 1024
features = 8192
num_groups = 256

# Create random inputs
x = torch.randn(batch_size, features)
weight = torch.randn(features)  # GroupNorm weight is per feature
bias = torch.randn(features)    # GroupNorm bias is per feature

# Compute GroupNorm manually
group_size = features // num_groups

output_manual = torch.zeros_like(x)

for batch in range(batch_size):
    for group in range(num_groups):
        start = group * group_size
        end = start + group_size
        
        # Extract group
        x_group = x[batch, start:end]
        
        # Calculate mean and variance
        mean = x_group.mean()
        var = x_group.var(unbiased=False)
        
        # Normalize and apply linear transformation
        inv_std = torch.rsqrt(var + 1e-05)
        x_normalized = weight[start:end] * (x_group - mean) * inv_std + bias[start:end]
        
        # Write to output
        output_manual[batch, start:end] = x_normalized

# Compute with PyTorch
group_norm = nn.GroupNorm(num_groups, features)
group_norm.weight.data.copy_(weight)
group_norm.bias.data.copy_(bias)
output_pytorch = group_norm(x)

# Check difference
diff = torch.max(torch.abs(output_manual - output_pytorch))
print(f"Max difference: {diff}")
