import torch
import torch.nn as nn

# Enable TF32 for faster matrix operations
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


class ModelNew(nn.Module):
    """
    Performs an optimized pointwise 2D convolution operation using PyTorch's matrix multiplication.
    """
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Initialize parameters to preserve state_dict compatibility
        self.conv1d = nn.Module()
        self.conv1d.weight = nn.Parameter(torch.empty(out_channels, in_channels, 1, 1))
        
        if bias:
            self.conv1d.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.conv1d.bias = None

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the optimized pointwise 2D convolution.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, height, width).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, height, width).
        """
        # Use view instead of permute for faster reshaping
        batch_size = x.size(0)
        height = x.size(2)
        width = x.size(3)
        
        # Reshape input to 2D: (N, C, H, W) -> (N, C, H*W) -> (N*H*W, C)
        x_reshaped = x.reshape(batch_size, self.in_channels, -1).permute(0, 2, 1).reshape(-1, self.in_channels)
        
        # Reshape weight to 2D: (O, C, 1, 1) -> (O, C)
        weight_reshaped = self.conv1d.weight.reshape(self.out_channels, self.in_channels)
        
        # Use torch.compile optimized matrix multiplication
        output_reshaped = x_reshaped @ weight_reshaped.t()
        
        # Add bias if present
        if self.conv1d.bias is not None:
            output_reshaped += self.conv1d.bias
        
        # Reshape back: (N*H*W, O) -> (N, H*W, O) -> (N, O, H*W) -> (N, O, H, W)
        output = output_reshaped.reshape(batch_size, height * width, self.out_channels).permute(0, 2, 1).reshape(batch_size, self.out_channels, height, width)
        
        return output
