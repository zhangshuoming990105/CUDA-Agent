import torch
import torch.nn as nn
import model

class DebugModel(nn.Module):
    def __init__(self):
        super(DebugModel, self).__init__()

    def forward(self, predictions, targets):
        print(f"predictions shape: {predictions.shape}")
        print(f"targets shape: {targets.shape}")
        
        # Try different broadcasting approaches
        try:
            result1 = predictions * targets
            print(f"Direct multiply shape: {result1.shape}")
        except Exception as e:
            print(f"Direct multiply error: {e}")
        
        try:
            result2 = predictions * targets.unsqueeze(1)
            print(f"Unsqueeze dim1 shape: {result2.shape}")
        except Exception as e:
            print(f"Unsqueeze dim1 error: {e}")
            
        try:
            result3 = predictions * targets.unsqueeze(0)
            print(f"Unsqueeze dim0 shape: {result3.shape}")
        except Exception as e:
            print(f"Unsqueeze dim0 error: {e}")
            
        return 0.0

# Test
m = DebugModel()
inputs = model.get_inputs()
print("Inputs from get_inputs():")
print(f"  Input 0 shape: {inputs[0].shape}")
print(f"  Input 1 shape: {inputs[1].shape}")
m(*inputs)
