import torch

# Create smaller sample inputs
predictions = torch.randn(128, 128)
targets = torch.randint(0, 2, (128,)).float() * 2 - 1

# Calculate using the original formula
result = torch.mean(torch.clamp(1 - predictions * targets, min=0))

print(f"Result shape: {result.shape}")
print(f"Result value: {result.item()}")

# Calculate manually
sum_val = 0.0
count = 0.0

for i in range(128):
    t = targets[i]
    for j in range(128):
        p = predictions[i, j]
        val = max(1.0 - p * t, 0.0)
        sum_val += val
        count += 1.0

manual_mean = sum_val / count
print(f"Manual mean: {manual_mean}")
print(f"Are equal? {abs(result.item() - manual_mean) < 1e-6}")

# Check broadcasting
broadcasted_targets = targets.unsqueeze(1)
result2 = torch.mean(torch.clamp(1 - predictions * broadcasted_targets, min=0))
print(f"Result with unsqueeze: {result2.item()}")
