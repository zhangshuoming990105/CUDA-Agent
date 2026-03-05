import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    A model that computes Kullback-Leibler Divergence for comparing two distributions.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, predictions, targets):
        return cuda_extension.kl_div_batchmean_forward(predictions, targets)
