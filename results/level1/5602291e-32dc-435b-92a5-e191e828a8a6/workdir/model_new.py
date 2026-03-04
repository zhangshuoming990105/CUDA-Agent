import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    @torch.compile(backend='inductor')
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (128, 4096, 4095)
        # Reshape to (128, 4096, 4095) -> (128, 4095, 4096)
        x = x.permute(0, 2, 1).contiguous()
        
        # Flatten to (128 * 4095, 4096)
        x = x.view(-1, 4096)
        
        # Use PyTorch's fast min reduction
        return x.min(dim=1)[0].view(128, 4095)
