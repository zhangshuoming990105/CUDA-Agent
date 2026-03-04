import torch
import torch.nn as nn
from model import Model, get_inputs

# Create model and inputs
model = Model(8, 64, 3)
inputs = get_inputs()
x = inputs[0]

# Print actual output shape
with torch.no_grad():
    output = model(x)

print(f"Input shape: {x.shape}")
print(f"Actual output shape: {output.shape}")
print(f"Expected output shape (if padding=1): {x.shape[0], 64, 128, 128}")