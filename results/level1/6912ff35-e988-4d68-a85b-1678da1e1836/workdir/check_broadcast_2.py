import torch

# Create sample inputs
predictions = torch.tensor([[1, 2, 3], [4, 5, 6]])  # shape (2, 3)
targets = torch.tensor([10, 20])  # shape (2,)

# This should work - broadcasting (2,) to (2, 3)
result = predictions * targets.unsqueeze(1)

print("predictions:")
print(predictions)

print("targets:")
print(targets)

print("targets.unsqueeze(1):")
print(targets.unsqueeze(1))

print("result:")
print(result)
