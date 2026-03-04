import torch
import torch.nn.functional as F
from model import Model, get_inputs

# Create model and inputs
model = Model(8, 64, 3)
inputs = get_inputs()
x = inputs[0]

# Print shapes
print(f"Input shape: {x.shape}")
output = model(x)
print(f"Output shape: {output.shape}")

# Calculate expected output shape for Conv2d
# Formula for Conv2d output: H_out = floor((H_in + 2*P - D*(K-1) -1)/S + 1)
H_in = 128
K = 3
P = 0  # default for kernel_size=3
S = 1  # default for kernel_size=3
D = 1  # default for kernel_size=3
H_out = (H_in + 2*P - D*(K-1) -1) // S + 1
print(f"Expected output height/width: {H_out}x{H_out}")

# Test hardswish calculation
x_val = -4.0
hardswished = x_val * min(max(x_val + 3, 0), 6) / 6
print(f"Hardswish(-4.0): {hardswished}")

x_val = 3.0
hardswished = x_val * min(max(x_val + 3, 0), 6) / 6
print(f"Hardswish(3.0): {hardswished}")

x_val = 10.0
hardswished = x_val * min(max(x_val + 3, 0), 6) / 6
print(f"Hardswish(10.0): {hardswished}")