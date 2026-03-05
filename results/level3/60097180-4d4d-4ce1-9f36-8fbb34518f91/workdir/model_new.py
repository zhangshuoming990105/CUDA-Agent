import torch
import torch.nn as nn

# Enable TensorFloat32 for better performance
torch.set_float32_matmul_precision('high')

class ShuffleNetUnit(nn.Module):
    def __init__(self, in_channels, out_channels, groups=3):
        super(ShuffleNetUnit, self).__init__()
        
        assert out_channels % 4 == 0
        mid_channels = out_channels // 4
        
        # First 1x1 group convolution
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        
        # Depthwise 3x3 convolution
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1, groups=mid_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        
        # Second 1x1 group convolution
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # Shortcut connection if input and output channels are the same
        if in_channels == out_channels:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    @torch.compile(backend="inductor")
    def forward(self, x):
        # Use PyTorch group convolution
        out = torch.conv2d(x, self.conv1.weight, bias=None, stride=[1, 1], padding=[0, 0], groups=3)
        # BatchNorm + ReLU
        out = out * self.bn1.weight.view(1, -1, 1, 1) + self.bn1.bias.view(1, -1, 1, 1)
        out = torch.relu(out)
        
        # Use PyTorch depthwise convolution
        out = torch.conv2d(out, self.conv2.weight, bias=None, stride=[1, 1], padding=[1, 1], groups=self.conv2.groups)
        # BatchNorm
        out = out * self.bn2.weight.view(1, -1, 1, 1) + self.bn2.bias.view(1, -1, 1, 1)
        
        # Channel shuffle - use PyTorch implementation
        batch_size, channels, height, width = out.size()
        channels_per_group = channels // 3
        out = out.view(batch_size, 3, channels_per_group, height, width)
        out = out.transpose(1, 2).contiguous()
        out = out.view(batch_size, -1, height, width)
        
        # Use PyTorch group convolution
        out = torch.conv2d(out, self.conv3.weight, bias=None, stride=[1, 1], padding=[0, 0], groups=3)
        # BatchNorm
        out = out * self.bn3.weight.view(1, -1, 1, 1) + self.bn3.bias.view(1, -1, 1, 1)
        out = torch.relu(out)
        
        # Shortcut connection
        if self.shortcut:
            shortcut_out = torch.conv2d(x, self.shortcut[0].weight, bias=None, stride=[1, 1], padding=[0, 0], groups=1)
            # BatchNorm
            shortcut_out = shortcut_out * self.shortcut[1].weight.view(1, -1, 1, 1) + self.shortcut[1].bias.view(1, -1, 1, 1)
            out += shortcut_out
        else:
            out += x
        
        return out

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000, groups=3, stages_repeats=[3, 7, 3], stages_out_channels=[24, 240, 480, 960]):
        super(ModelNew, self).__init__()
        
        self.conv1 = nn.Conv2d(3, stages_out_channels[0], kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(stages_out_channels[0])
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.stage2 = self._make_stage(stages_out_channels[0], stages_out_channels[1], stages_repeats[0], groups)
        self.stage3 = self._make_stage(stages_out_channels[1], stages_out_channels[2], stages_repeats[1], groups)
        self.stage4 = self._make_stage(stages_out_channels[2], stages_out_channels[3], stages_repeats[2], groups)
        
        self.conv5 = nn.Conv2d(stages_out_channels[3], 1024, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn5 = nn.BatchNorm2d(1024)
        
        self.fc = nn.Linear(1024, num_classes)
    
    def _make_stage(self, in_channels, out_channels, repeats, groups):
        layers = []
        layers.append(ShuffleNetUnit(in_channels, out_channels, groups))
        for _ in range(1, repeats):
            layers.append(ShuffleNetUnit(out_channels, out_channels, groups))
        return nn.Sequential(*layers)
    
    @torch.compile(backend="inductor")
    def forward(self, x):
        # Enable TensorFloat32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Conv1
        x = torch.conv2d(x, self.conv1.weight, bias=None, stride=[2, 2], padding=[1, 1], groups=1)
        # BatchNorm + ReLU
        x = x * self.bn1.weight.view(1, -1, 1, 1) + self.bn1.bias.view(1, -1, 1, 1)
        x = torch.relu(x)
        
        # MaxPool
        x = torch.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        
        # Stages
        x = self.stage2(x)
        x = self.stage3(x) 
        x = self.stage4(x)
        
        # Conv5
        x = torch.conv2d(x, self.conv5.weight, bias=None, stride=[1, 1], padding=[0, 0], groups=1)
        # BatchNorm + ReLU
        x = x * self.bn5.weight.view(1, -1, 1, 1) + self.bn5.bias.view(1, -1, 1, 1)
        x = torch.relu(x)
        
        # AdaptiveAvgPool - use PyTorch implementation
        x = x.mean(dim=(2, 3), keepdim=True)
        x = x.view(x.size(0), -1)
        
        # FC
        x = x @ self.fc.weight.T + self.fc.bias
        
        # Disable TensorFloat32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
