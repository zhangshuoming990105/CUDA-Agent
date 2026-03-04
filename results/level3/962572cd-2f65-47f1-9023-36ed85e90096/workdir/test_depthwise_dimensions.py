import torch
import torch.nn as nn

# Test dimensions for depthwise convolution
in_channels = 112
expand_ratio = 6
hidden_dim = in_channels * expand_ratio

# Create a dummy input
x = torch.randn(10, hidden_dim, 224, 224)

# Create depthwise conv
depthwise_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=5, stride=2, padding=2, groups=hidden_dim, bias=False)
output = depthwise_conv(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Weight shape: {depthwise_conv.weight.shape}")
