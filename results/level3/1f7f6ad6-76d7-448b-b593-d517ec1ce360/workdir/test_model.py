import torch
import torch.nn as nn
from model import initialize_model, get_inputs

# Initialize model
model = initialize_model()
model.eval()

# Get inputs
inputs = get_inputs()

# Forward pass
with torch.no_grad():
    output = model(*inputs)
    
# Print some info
print(f"Output shape: {output.shape}")
print(f"BatchNorm weight shape: {model.batch_norm.weight.shape}")
print(f"BatchNorm running_mean shape: {model.batch_norm.running_mean.shape}")
print(f"Clusters shape: {model.clusters.shape}")
print(f"Clusters2 shape: {model.clusters2.shape}")
print(f"\nFirst 5 elements of output[0]: {output[0][:5]}")
print(f"Last 5 elements of output[0]: {output[0][-5:]}")

# Check if any NaNs or Infs
print(f"\nHas NaN: {torch.isnan(output).any()}")
print(f"Has Inf: {torch.isinf(output).any()}")
