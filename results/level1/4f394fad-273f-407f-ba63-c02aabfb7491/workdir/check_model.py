import torch
import torch.nn as nn
from model import Model

# Create model
in_channels = 64
out_channels = 128 
kernel_size = (5, 7)
model = Model(in_channels, out_channels, kernel_size)

# Create dummy input
x = torch.rand(8, 64, 512, 256)
print(f"Input shape: {x.shape}")
print(f"Input format: NCHW")

# Check weight shape
print(f"Weight shape: {model.conv2d.weight.shape}")
