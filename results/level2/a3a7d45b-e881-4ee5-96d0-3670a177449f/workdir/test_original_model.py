import torch

# Create test input
batch_size = 1024
in_features = 8192
out_features = 8192

x = torch.rand(batch_size, in_features)
weight = torch.rand(out_features, in_features)
bias = torch.rand(out_features)

# Original model forward
gemm_out = x @ weight.T + bias
max_val = gemm_out.max(dim=1, keepdim=True).values
mean_val = max_val.mean(dim=1, keepdim=True)  # this is over dim=1 which has size 1
result = max_val - mean_val

print(f"max_val shape: {max_val.shape}")
print(f"mean_val shape: {mean_val.shape}")
print(f"result shape: {result.shape}")
print(f"result mean: {result.mean()}")
print(f"result max: {result.max()}")
print(f"result min: {result.min()}")