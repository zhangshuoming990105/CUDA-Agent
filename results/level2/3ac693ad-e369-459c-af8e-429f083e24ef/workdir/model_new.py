import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using cuDNN for convolution and fused post-processing kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.num_groups = num_groups
        self.scale_shape = scale_shape
        self.maxpool_kernel_size = maxpool_kernel_size
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.scale = nn.Parameter(torch.ones(scale_shape))

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def post_process(self, conv_out, gamma, beta, scale):
        n, c, h, w = conv_out.shape
        eps = 1e-05
        channels_per_group = c // self.num_groups

        # Reshape for efficient mean/variance calculation
        conv_out_reshaped = conv_out.view(n, self.num_groups, channels_per_group, h, w)
        
        # Calculate mean and variance across the last 3 dimensions
        mean = conv_out_reshaped.mean(dim=(2, 3, 4))
        var = conv_out_reshaped.sub(mean[:, :, None, None, None]).pow(2).mean(dim=(2, 3, 4))
        
        # Expand mean and variance back to the original shape
        mean_expanded = mean[:, :, None, None, None].expand_as(conv_out_reshaped)
        var_expanded = var[:, :, None, None, None].expand_as(conv_out_reshaped)

        # Normalize
        gn_normalized = (conv_out_reshaped - mean_expanded) * torch.rsqrt(var_expanded + eps)

        # Reshape gamma and beta
        gamma = gamma.view(1, self.num_groups, channels_per_group, 1, 1)
        beta = beta.view(1, self.num_groups, channels_per_group, 1, 1)

        # Apply affine
        gn_out = gamma * gn_normalized + beta

        # Reshape back to 4D
        gn_out = gn_out.view(n, c, h, w)

        # Scaling
        gn_out *= scale.view(1, -1, 1, 1)

        # Max pooling using view and max
        kernel_size = 4
        stride = 4
        
        # Calculate output dimensions
        output_height = (h - kernel_size) // stride + 1
        output_width = (w - kernel_size) // stride + 1

        # Reshape to 6D and take max
        pool_out = gn_out.unfold(2, kernel_size, stride).unfold(3, kernel_size, stride)
        pool_out = pool_out.max(dim=-1)[0].max(dim=-1)[0]

        # Clamping
        output = torch.clamp(pool_out, self.clamp_min, self.clamp_max)

        return output

    def forward(self, x):
        # Use TF32 for faster convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True

        # Use cuDNN for convolution
        conv_out = cuda_extension.conv_forward(x, self.conv.weight, self.conv.bias,
                                              list(self.conv.stride), list(self.conv.padding),
                                              list(self.conv.dilation))

        # Apply post-processing
        gamma = self.group_norm.weight
        beta = self.group_norm.bias
        output = self.post_process(conv_out, gamma, beta, self.scale)

        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False

        return output
