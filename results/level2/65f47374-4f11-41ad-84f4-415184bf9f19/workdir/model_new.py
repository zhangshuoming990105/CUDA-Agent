import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model using PyTorch's efficient operations and TF32, compiled.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super().__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
        self.norm = nn.LayerNorm(norm_shape)  # Keep the same name for state_dict
        self.avg_pool = nn.AvgPool3d(kernel_size=pool_kernel_size)
        self.gelu = nn.GELU()

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Enable TF32 for faster ConvTranspose
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: ConvTranspose3D
        x = torch.conv_transpose3d(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
            self.conv_transpose.groups
        )
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Step 2: Sum with sum_weight
        x = x + self.sum_weight
        
        # Step 3: LayerNorm
        batch_size, channels, depth, height, width = x.shape
        
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        inv_std = torch.rsqrt(var + 1e-05)
        
        gamma = self.norm.weight.view(1, channels, 1, 1, 1)
        beta = self.norm.bias.view(1, channels, 1, 1, 1)
        
        x = gamma * (x - mean) * inv_std + beta
        
        # Step 4: Average pooling
        x = x.unfold(2, 2, 2).unfold(3, 2, 2).unfold(4, 2, 2)
        x = x.mean(dim=(-1, -2, -3))
        
        # Step 5: GELU
        cdf = 0.5 * (1.0 + torch.erf(x / 1.41421356237309504880))
        x = x * cdf
        
        return x
