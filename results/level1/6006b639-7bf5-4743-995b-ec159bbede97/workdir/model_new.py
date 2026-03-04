import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    A model that computes Cross Entropy Loss for multi-class classification tasks using a custom fused CUDA kernel.

    Parameters:
        None
    """

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, predictions, targets):
        loss_val, _ = cuda_extension.fused_cross_entropy_forward(predictions, targets)
        return loss_val
