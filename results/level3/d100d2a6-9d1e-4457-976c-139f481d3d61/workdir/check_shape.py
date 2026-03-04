import torch
import torch.nn as nn

# Create a test model to check the shapes
class TestModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
    
    def forward(self, x):
        out = self.conv1(x)
        print(f"conv1 output shape: {out.shape}")
        return out

# Test input
input = torch.randn(10, 3, 224, 224)
model = TestModel()
output = model(input)
print(f"Input shape: {input.shape}")
print(f"Output shape: {output.shape}")