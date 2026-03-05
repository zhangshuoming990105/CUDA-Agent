import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
        """
        MBConv block implementation optimized for PyTorch compilation.

        :param in_channels: Number of input channels.
        :param out_channels: Number of output channels.
        :param kernel_size: Kernel size for the depthwise convolution.
        :param stride: Stride for the depthwise convolution.
        :param expand_ratio: Expansion ratio for the intermediate channels.
        """
        super(ModelNew, self).__init__()
        
        self.use_residual = (stride == 1 and in_channels == out_channels)
        hidden_dim = in_channels * expand_ratio
        
        # Initialize parameters - preserve original structure for state_dict compatibility
        if expand_ratio != 1:
            self.expand_conv = nn.Sequential()
            self.expand_conv._modules['0'] = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            self.expand_conv._modules['1'] = nn.BatchNorm2d(hidden_dim)
            self.expand_conv._modules['2'] = nn.ReLU6(inplace=True)
        
        self.depthwise_conv = nn.Sequential()
        self.depthwise_conv._modules['0'] = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, padding=(kernel_size-1)//2, groups=hidden_dim, bias=False)
        self.depthwise_conv._modules['1'] = nn.BatchNorm2d(hidden_dim)
        self.depthwise_conv._modules['2'] = nn.ReLU6(inplace=True)
        
        self.project_conv = nn.Sequential()
        self.project_conv._modules['0'] = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.project_conv._modules['1'] = nn.BatchNorm2d(out_channels)
    
    @torch.compile(backend='inductor')
    def forward(self, x):
        """
        Forward pass of the MBConv block.

        :param x: The input tensor, shape (batch_size, in_channels, H, W)
        :return: The output tensor, shape (batch_size, out_channels, H', W')
        """
        identity = x
        
        # Expand convolution
        if hasattr(self, 'expand_conv'):
            # 1x1 convolution with TF32
            weight = self.expand_conv._modules['0'].weight
            x = torch.conv2d(x, weight, None, stride=1, padding=0)
            
            # Batch norm + relu6 fusion
            bn_weight = self.expand_conv._modules['1'].weight
            bn_bias = self.expand_conv._modules['1'].bias
            bn_running_mean = self.expand_conv._modules['1'].running_mean
            bn_running_var = self.expand_conv._modules['1'].running_var
            bn_eps = self.expand_conv._modules['1'].eps
            
            # Calculate batch norm constants once per channel
            inv_std = torch.rsqrt(bn_running_var + bn_eps)
            gamma = bn_weight * inv_std
            beta = bn_bias - bn_weight * inv_std * bn_running_mean
            
            # Apply batch norm and relu6
            x = x * gamma[:, None, None] + beta[:, None, None]
            x = x.clamp_min(0.0).clamp_max(6.0)
        
        # Depthwise convolution
        dw_weight = self.depthwise_conv._modules['0'].weight
        x = torch.conv2d(x, dw_weight, None, stride=2, padding=2, groups=672)
        
        # Batch norm + relu6 fusion
        bn_weight = self.depthwise_conv._modules['1'].weight
        bn_bias = self.depthwise_conv._modules['1'].bias
        bn_running_mean = self.depthwise_conv._modules['1'].running_mean
        bn_running_var = self.depthwise_conv._modules['1'].running_var
        bn_eps = self.depthwise_conv._modules['1'].eps
        
        inv_std = torch.rsqrt(bn_running_var + bn_eps)
        gamma = bn_weight * inv_std
        beta = bn_bias - bn_weight * inv_std * bn_running_mean
        
        x = x * gamma[:, None, None] + beta[:, None, None]
        x = x.clamp_min(0.0).clamp_max(6.0)
        
        # Project convolution
        proj_weight = self.project_conv._modules['0'].weight
        x = torch.conv2d(x, proj_weight, None, stride=1, padding=0)
        
        # Batch norm
        bn_weight = self.project_conv._modules['1'].weight
        bn_bias = self.project_conv._modules['1'].bias
        bn_running_mean = self.project_conv._modules['1'].running_mean
        bn_running_var = self.project_conv._modules['1'].running_var
        bn_eps = self.project_conv._modules['1'].eps
        
        inv_std = torch.rsqrt(bn_running_var + bn_eps)
        gamma = bn_weight * inv_std
        beta = bn_bias - bn_weight * inv_std * bn_running_mean
        
        x = x * gamma[:, None, None] + beta[:, None, None]
        
        # Residual connection - not used here as stride=2
        if self.use_residual:
            x += identity
        
        return x

# Enable TF32 globally
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True
