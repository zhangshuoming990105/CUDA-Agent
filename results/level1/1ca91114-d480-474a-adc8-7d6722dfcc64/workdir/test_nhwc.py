import torch
import torch.nn as nn

# Check dimensions
x_nchw = torch.rand(8, 3, 16, 128, 128)
print(f"Input NCHW: {x_nchw.shape}")

# Convert to NHWC
x_nhwc = x_nchw.permute(0, 2, 3, 4, 1).contiguous()
print(f"Input NHWC: {x_nhwc.shape}")

# Create a dummy weight
weight = torch.rand(64, 3, 3, 5, 7)
print(f"Weight: {weight.shape}")

# Print what the dimensions should be for the output
out_d0 = 8
out_d1 = 64
out_d2 = (16 + 0 - 3) // 1 + 1  # D
out_d3 = (128 + 0 - 5) // 1 + 1 # H
out_d4 = (128 + 0 - 7) // 1 + 1 # W
print(f"\nExpected output shape (N, C, D, H, W): ({out_d0}, {out_d1}, {out_d2}, {out_d3}, {out_d4})")

# If we use NHWC input to convolution, what output shape would cuDNN expect?
print(f"If input was NHWC, output would likely be NHWC: ({out_d0}, {out_d2}, {out_d3}, {out_d4}, {out_d1})")
