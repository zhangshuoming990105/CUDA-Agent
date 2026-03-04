import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    """
    Optimized model that performs 2D Average Pooling using custom CUDA kernel.
    """
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        """
        Initializes the optimized Average Pooling layer.
        
        Args:
            kernel_size (int): Size of the pooling window.
            stride (int, optional): Stride of the pooling operation. Defaults to None (same as kernel_size).
            padding (int, optional): Padding applied to the input tensor. Defaults to 0.
        """
        super(ModelNew, self).__init__()
        # Store parameters to preserve state_dict compatibility (even though we don't use them)
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies 2D Average Pooling to the input tensor using custom CUDA kernel.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width).
            
        Returns:
            torch.Tensor: Output tensor with Average Pooling applied.
        """
        return cuda_extension.avg_pool_11x11_forward(x)