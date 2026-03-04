import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model that performs Instance Normalization using custom CUDA kernel.
    """
    def __init__(self, num_features: int):
        """
        Initializes the optimized InstanceNorm layer.
        
        Args:
            num_features (int): Number of features in the input tensor.
        """
        super(ModelNew, self).__init__()
        self.num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies optimized Instance Normalization to the input tensor.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features, height, width).
            
        Returns:
            torch.Tensor: Output tensor with Instance Normalization applied, same shape as input.
        """
        return cuda_extension.instance_norm_vectorized_forward(x)
