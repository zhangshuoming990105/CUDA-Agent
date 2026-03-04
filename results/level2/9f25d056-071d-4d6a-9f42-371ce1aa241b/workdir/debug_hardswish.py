import torch
import torch.nn.functional as F
import numpy as np

# Test PyTorch hardswish
x = torch.tensor([-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 10.0])
hardswished = F.hardswish(x)
relu_after = F.relu(hardswished)
print(f"PyTorch hardswish: {hardswished}")
print(f"PyTorch relu after hardswish: {relu_after}")

# Test my implementation
def my_fused(x_val):
    val = x_val * min(max(x_val + 3.0, 0.0), 6.0) / 6.0
    return val

print("\nMy implementation:")
for x_val in [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 10.0]:
    print(f"fused({x_val}) = {my_fused(x_val)}")