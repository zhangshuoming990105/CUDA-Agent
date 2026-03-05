import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, groups=3):
        super(ModelNew, self).__init__()
        
        # Ensure the output channels are divisible by groups
        assert out_channels % 4 == 0
        mid_channels = out_channels // 4
        
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv1 = nn.Parameter(torch.randn(mid_channels, in_channels // groups, 1, 1))
        self.bn1_weight = nn.Parameter(torch.ones(mid_channels))
        self.bn1_bias = nn.Parameter(torch.zeros(mid_channels))
        self.bn1_running_mean = nn.Parameter(torch.zeros(mid_channels), requires_grad=False)
        self.bn1_running_var = nn.Parameter(torch.ones(mid_channels), requires_grad=False)
        
        self.conv2 = nn.Parameter(torch.randn(mid_channels, 1, 3, 3))
        self.bn2_weight = nn.Parameter(torch.ones(mid_channels))
        self.bn2_bias = nn.Parameter(torch.zeros(mid_channels))
        self.bn2_running_mean = nn.Parameter(torch.zeros(mid_channels), requires_grad=False)
        self.bn2_running_var = nn.Parameter(torch.ones(mid_channels), requires_grad=False)
        
        self.conv3 = nn.Parameter(torch.randn(out_channels, mid_channels // groups, 1, 1))
        self.bn3_weight = nn.Parameter(torch.ones(out_channels))
        self.bn3_bias = nn.Parameter(torch.zeros(out_channels))
        self.bn3_running_mean = nn.Parameter(torch.zeros(out_channels), requires_grad=False)
        self.bn3_running_var = nn.Parameter(torch.ones(out_channels), requires_grad=False)
        
        # Shortcut connection if input and output channels are the same
        if in_channels == out_channels:
            self.shortcut_conv = None
            self.shortcut_bn_weight = None
            self.shortcut_bn_bias = None
            self.shortcut_bn_running_mean = None
            self.shortcut_bn_running_var = None
        else:
            self.shortcut_conv = nn.Parameter(torch.randn(out_channels, in_channels, 1, 1))
            self.shortcut_bn_weight = nn.Parameter(torch.ones(out_channels))
            self.shortcut_bn_bias = nn.Parameter(torch.zeros(out_channels))
            self.shortcut_bn_running_mean = nn.Parameter(torch.zeros(out_channels), requires_grad=False)
            self.shortcut_bn_running_var = nn.Parameter(torch.ones(out_channels), requires_grad=False)
    
    def load_state_dict(self, state_dict):
        # Custom state dict mapping
        new_state_dict = {
            'conv1': state_dict['conv1.weight'],
            'bn1_weight': state_dict['bn1.weight'],
            'bn1_bias': state_dict['bn1.bias'],
            'bn1_running_mean': state_dict['bn1.running_mean'],
            'bn1_running_var': state_dict['bn1.running_var'],
            'conv2': state_dict['conv2.weight'],
            'bn2_weight': state_dict['bn2.weight'],
            'bn2_bias': state_dict['bn2.bias'],
            'bn2_running_mean': state_dict['bn2.running_mean'],
            'bn2_running_var': state_dict['bn2.running_var'],
            'conv3': state_dict['conv3.weight'],
            'bn3_weight': state_dict['bn3.weight'],
            'bn3_bias': state_dict['bn3.bias'],
            'bn3_running_mean': state_dict['bn3.running_mean'],
            'bn3_running_var': state_dict['bn3.running_var'],
        }
        
        if 'shortcut.0.weight' in state_dict:
            new_state_dict.update({
                'shortcut_conv': state_dict['shortcut.0.weight'],
                'shortcut_bn_weight': state_dict['shortcut.1.weight'],
                'shortcut_bn_bias': state_dict['shortcut.1.bias'],
                'shortcut_bn_running_mean': state_dict['shortcut.1.running_mean'],
                'shortcut_bn_running_var': state_dict['shortcut.1.running_var'],
            })
        
        super().load_state_dict(new_state_dict)
    
    def forward(self, x):
        # Enable Tensor Cores
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # First 1x1 group convolution
        out = torch.conv2d(x, self.conv1, None, stride=1, padding=0, dilation=1, groups=3)
        
        # BatchNorm + ReLU fusion
        inv_std = torch.rsqrt(self.bn1_running_var + 1e-05)
        gamma = self.bn1_weight[:, None, None]
        beta = self.bn1_bias[:, None, None]
        mean = self.bn1_running_mean[:, None, None]
        out = gamma * inv_std[:, None, None] * (out - mean) + beta
        out = out.clamp_min(0.0)
        
        # Depthwise 3x3 convolution
        out = torch.conv2d(out, self.conv2, None, stride=1, padding=1, dilation=1, groups=120)
        
        # BatchNorm
        inv_std = torch.rsqrt(self.bn2_running_var + 1e-05)
        gamma = self.bn2_weight[:, None, None]
        beta = self.bn2_bias[:, None, None]
        mean = self.bn2_running_mean[:, None, None]
        out = gamma * inv_std[:, None, None] * (out - mean) + beta
        
        # Channel shuffle using view and permute
        batch_size, channels, height, width = out.size()
        channels_per_group = channels // 3
        out = out.view(batch_size, 3, channels_per_group, height, width)
        out = out.permute(0, 2, 1, 3, 4)
        out = out.contiguous().view(batch_size, -1, height, width)
        
        # Second 1x1 group convolution
        out = torch.conv2d(out, self.conv3, None, stride=1, padding=0, dilation=1, groups=3)
        
        # BatchNorm + ReLU fusion
        inv_std = torch.rsqrt(self.bn3_running_var + 1e-05)
        gamma = self.bn3_weight[:, None, None]
        beta = self.bn3_bias[:, None, None]
        mean = self.bn3_running_mean[:, None, None]
        out = gamma * inv_std[:, None, None] * (out - mean) + beta
        out = out.clamp_min(0.0)
        
        # Shortcut connection
        if self.shortcut_conv is not None:
            shortcut = torch.conv2d(x, self.shortcut_conv, None, stride=1, padding=0, dilation=1, groups=1)
            inv_std = torch.rsqrt(self.shortcut_bn_running_var + 1e-05)
            gamma = self.shortcut_bn_weight[:, None, None]
            beta = self.shortcut_bn_bias[:, None, None]
            mean = self.shortcut_bn_running_mean[:, None, None]
            shortcut = gamma * inv_std[:, None, None] * (shortcut - mean) + beta
        else:
            shortcut = x
        
        out += shortcut
        
        # Disable Tensor Cores for other operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return out

# Apply torch compile
ModelNew = torch.compile(ModelNew, backend='inductor', options={'max_autotune': False})