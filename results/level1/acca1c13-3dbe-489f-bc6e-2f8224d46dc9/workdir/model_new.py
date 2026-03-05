import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """
    Optimized version of TripletMarginLoss using fused PyTorch operations.
    """
    def __init__(self, margin=1.0):
        super(ModelNew, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        # Enable TF32 for faster operations
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Compute differences
        pos_diff = anchor.sub(positive)
        neg_diff = anchor.sub(negative)
        
        # Compute squared norms
        pos_norm_sq = pos_diff.pow(2).sum(dim=1)
        neg_norm_sq = neg_diff.pow(2).sum(dim=1)
        
        # Compute square roots
        pos_norm = pos_norm_sq.sqrt()
        neg_norm = neg_norm_sq.sqrt()
        
        # Compute loss and apply mean reduction
        loss = pos_norm.sub(neg_norm).add(self.margin).clamp_min(0.0).mean()
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return loss

# Use torch.compile with optimization flags
ModelNew = torch.compile(ModelNew, backend='inductor', options={
    'max_autotune': True,
    'epilogue_fusion': True,
    'coordinate_descent_tuning': True,
})
