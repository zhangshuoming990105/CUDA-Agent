import torch
import torch.nn as nn


@torch.compile(backend='inductor', options={'max_autotune': True})
class ModelNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(ModelNew, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels * self.expansion),
        )
        self.stride = stride

    def forward(self, x):
        identity = x

        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True

        # First convolution
        out = torch.conv2d(x, self.conv1.weight, bias=None, stride=self.conv1.stride,
                           padding=self.conv1.padding, dilation=self.conv1.dilation)
        
        # BatchNorm + ReLU
        running_mean = self.bn1.running_mean
        running_var = self.bn1.running_var
        weight = self.bn1.weight
        bias = self.bn1.bias
        eps = self.bn1.eps
        
        out = weight.view(1, -1, 1, 1) * (out - running_mean.view(1, -1, 1, 1)) / \
              torch.sqrt(running_var.view(1, -1, 1, 1) + eps) + bias.view(1, -1, 1, 1)
        out = out.clamp_min(0.0)

        # Second convolution
        out = torch.conv2d(out, self.conv2.weight, bias=None, stride=self.conv2.stride,
                           padding=self.conv2.padding, dilation=self.conv2.dilation)

        # Downsample path
        identity = torch.conv2d(x, self.downsample[0].weight, bias=None, stride=self.downsample[0].stride,
                                padding=self.downsample[0].padding, dilation=self.downsample[0].dilation)
        
        # Downsample batchnorm
        running_mean_ds = self.downsample[1].running_mean
        running_var_ds = self.downsample[1].running_var
        weight_ds = self.downsample[1].weight
        bias_ds = self.downsample[1].bias
        eps_ds = self.downsample[1].eps
        
        identity = weight_ds.view(1, -1, 1, 1) * (identity - running_mean_ds.view(1, -1, 1, 1)) / \
                  torch.sqrt(running_var_ds.view(1, -1, 1, 1) + eps_ds) + bias_ds.view(1, -1, 1, 1)

        # Second batchnorm + residual connection + ReLU
        running_mean2 = self.bn2.running_mean
        running_var2 = self.bn2.running_var
        weight2 = self.bn2.weight
        bias2 = self.bn2.bias
        eps2 = self.bn2.eps
        
        out = weight2.view(1, -1, 1, 1) * (out - running_mean2.view(1, -1, 1, 1)) / \
              torch.sqrt(running_var2.view(1, -1, 1, 1) + eps2) + bias2.view(1, -1, 1, 1)
        
        out += identity
        out = out.clamp_min(0.0)

        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False

        return out
