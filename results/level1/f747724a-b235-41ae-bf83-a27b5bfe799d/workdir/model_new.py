import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        # Use TF32 for faster calculations
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        loss = cuda_extension.smooth_l1_loss_mean_forward(predictions, targets)
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return loss
