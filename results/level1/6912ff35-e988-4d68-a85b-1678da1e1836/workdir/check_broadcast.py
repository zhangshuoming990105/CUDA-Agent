import torch

# Create sample inputs
predictions = torch.tensor([[1, 2], [3, 4], [5, 6]])  # shape (3, 2)
targets = torch.tensor([10, 20, 30])  # shape (3,)

# Multiply them
result = predictions * targets

print("predictions:")
print(predictions)

print("targets:")
print(targets)

print("result:")
print(result)
print("result shape:", result.shape)

# Now let's try with unsqueeze
result2 = predictions * targets.unsqueeze(1)
print("\nresult with unsqueeze:")
print(result2)
