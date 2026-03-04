import torch
import torch.nn as nn

# Create a small test case
batch_size = 1
in_channels = 1
out_channels = 1
kernel_size = 3
stride = 3
dilation = 4
length = 20  # Small enough to calculate manually

# Create Conv1d
conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=False)
conv.weight.data.zero_()
conv.weight.data[0, 0, 0] = 1.0
conv.weight.data[0, 0, 1] = 2.0 
conv.weight.data[0, 0, 2] = 3.0

# Create input - assign sequential values
x = torch.zeros((batch_size, in_channels, length))
for i in range(length):
    x[0, 0, i] = i

print(f"Input: {x.squeeze()}")
print(f"Weight: {conv.weight.squeeze()}")

# Calculate output using PyTorch
output = conv(x)
print(f"\nPyTorch output shape: {output.shape}")
print(f"PyTorch output: {output.squeeze()}")

# The correct formula for 1D convolution is:
# output[n, c, o] = sum_{k=0 to kernel_size-1} sum_{m=0 to in_channels-1} input[n, m, o*stride - k*dilation] * weight[c, m, k]

print("\nCorrect manual calculation:")
for o in range(output.shape[2]):
    start_pos = o * stride
    sum_val = 0.0
    for k in range(kernel_size):
        pos_in = start_pos - k * dilation
        if 0 <= pos_in < length:
            sum_val += x[0, 0, pos_in] * conv.weight[0, 0, k]
            print(f"  + input[{pos_in}] * weight[{k}] = {x[0, 0, pos_in]} * {conv.weight[0, 0, k]}")
    print(f"output[{o}] = {sum_val}")
