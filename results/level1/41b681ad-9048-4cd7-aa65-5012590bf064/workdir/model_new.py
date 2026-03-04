import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that performs Group Normalization using a custom CUDA kernel.
    """
    def __init__(self, num_features: int, num_groups: int):
        """
        Initializes the GroupNorm layer.

        Args:
            num_features (int): Number of features in the input tensor.
            num_groups (int): Number of groups to divide the channels into.
        """
        super(ModelNew, self).__init__()
        # Initialize parameters to match the original model's state_dict
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_features)
        # We'll use the parameters from self.gn (weight and bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Group Normalization to the input tensor using custom CUDA kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features, *).

        Returns:
            torch.Tensor: Output tensor with Group Normalization applied, same shape as input.
        """
        gamma = self.gn.weight
        beta = self.gn.bias
        return cuda_extension.group_norm_forward(x, gamma, beta)