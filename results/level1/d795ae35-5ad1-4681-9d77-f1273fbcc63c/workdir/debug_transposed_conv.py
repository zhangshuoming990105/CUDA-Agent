import torch
import torch.nn as nn

# Create a simple grouped transposed convolution
batch_size = 1
in_channels = 4
out_channels = 4
kernel_size = 3
stride = 2
padding = 1
groups = 2

conv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride, padding, groups=groups)
conv.weight.data.fill_(0)
conv.weight.data[0, 0, 0, 0, 0] = 1.0
conv.weight.data[2, 0, 0, 0, 0] = 1.0

# Create input with only one non-zero element in each group
x = torch.zeros(batch_size, in_channels, 2, 2, 2)
x[0, 0, 0, 0, 0] = 1.0  # First element in first group
x[0, 2, 0, 0, 0] = 1.0  # First element in second group

# Compute output
output = conv(x)
print(f"Output shape: {output.shape}")
print("\nOutput non-zero positions:")
non_zero = output.nonzero()
for pos in non_zero:
    print(tuple(pos.numpy()))
    print(f"  Value: {output[tuple(pos)].item()}")