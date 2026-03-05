import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    @torch.compile(backend='inductor', options={
        'max_autotune': True,
        'coordinate_descent_tuning': True,
    })
    def forward(self, predictions, targets):
        # Enable TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Calculate squared difference
        squared_diff = torch.sub(predictions, targets).square()
        
        # Calculate mean using view and mean to avoid multi-dim operations
        mean_val = squared_diff.flatten().mean()
        
        # Restore default
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return mean_val
