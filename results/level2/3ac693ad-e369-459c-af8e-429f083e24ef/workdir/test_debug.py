import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Original model
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = self.conv(x)
        print(f"conv_out shape: {x.shape}")
        x = self.group_norm(x)
        print(f"gn_out shape: {x.shape}")
        x = x * self.scale
        print(f"scale_out shape: {x.shape}")
        x = self.maxpool(x)
        print(f"pool_out shape: {x.shape}")
        x = torch.clamp(x, self.clamp_min, self.clamp_max)
        print(f"final_out shape: {x.shape}")
        return x

# Initialize model
batch_size = 128
in_channels = 8
out_channels = 64
height, width = 128, 128 
kernel_size = 3
num_groups = 16
scale_shape = (out_channels, 1, 1)
maxpool_kernel_size = 4
clamp_min = 0.0
clamp_max = 1.0

model = Model(in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max)

# Create input
x = torch.rand(batch_size, in_channels, height, width)
output = model(x)

print(f"\nInput shape: {x.shape}")
print(f"Output shape: {output.shape}")

# Calculate mean and variance
with torch.no_grad():
    conv_out = model.conv(x)
    n, c, h, w = conv_out.shape
    print(f"\nconv_out: n={n}, c={c}, h={h}, w={w}")
    
    # Reshape for group norm
    gn_input = conv_out.view(n, num_groups, -1)
    print(f"gn_input shape: {gn_input.shape}")
    
    mean = gn_input.mean(dim=2)
    var = gn_input.var(dim=2, unbiased=False)
    print(f"mean shape: {mean.shape}")
    print(f"var shape: {var.shape}")
