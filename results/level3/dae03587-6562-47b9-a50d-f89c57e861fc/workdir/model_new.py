import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        
        # MBConv blocks
        self.blocks = nn.ModuleList()
        
        # MBConv1 (32, 16, 1, 1)
        self.blocks.append(MBConvNew(32, 16, kernel_size=3, stride=1, expand_ratio=1))
        # MBConv6 (16, 24, 2, 6)
        self.blocks.append(MBConvNew(16, 24, kernel_size=3, stride=2, expand_ratio=6))
        # MBConv6 (24, 24, 1, 6)
        self.blocks.append(MBConvNew(24, 24, kernel_size=3, stride=1, expand_ratio=6))
        # MBConv6 (24, 40, 2, 6)
        self.blocks.append(MBConvNew(24, 40, kernel_size=5, stride=2, expand_ratio=6))
        # MBConv6 (40, 40, 1, 6)
        self.blocks.append(MBConvNew(40, 40, kernel_size=5, stride=1, expand_ratio=6))
        # MBConv6 (40, 80, 2, 6)
        self.blocks.append(MBConvNew(40, 80, kernel_size=3, stride=2, expand_ratio=6))
        # MBConv6 (80, 80, 1, 6)
        self.blocks.append(MBConvNew(80, 80, kernel_size=3, stride=1, expand_ratio=6))
        # MBConv6 (80, 112, 1, 6)
        self.blocks.append(MBConvNew(80, 112, kernel_size=5, stride=1, expand_ratio=6))
        # MBConv6 (112, 112, 1, 6)
        self.blocks.append(MBConvNew(112, 112, kernel_size=5, stride=1, expand_ratio=6))
        # MBConv6 (112, 192, 2, 6)
        self.blocks.append(MBConvNew(112, 192, kernel_size=5, stride=2, expand_ratio=6))
        # MBConv6 (192, 192, 1, 6)
        self.blocks.append(MBConvNew(192, 192, kernel_size=5, stride=1, expand_ratio=6))
        # MBConv6 (192, 192, 1, 6)
        self.blocks.append(MBConvNew(192, 192, kernel_size=5, stride=1, expand_ratio=6))
        # MBConv6 (192, 320, 1, 6)
        self.blocks.append(MBConvNew(192, 320, kernel_size=3, stride=1, expand_ratio=6))
        
        # Final convolutional layer
        self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(1280)
        
        # Fully connected layer
        self.fc = nn.Linear(1280, num_classes)
    
    def forward(self, x):
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Initial convolution
        x = cuda_extension.conv_forward(x, self.conv1.weight, None, [2, 2], [1, 1], [1, 1])
        
        # BatchNorm and ReLU
        x = cuda_extension.batchnorm_relu_forward(x, self.bn1.weight, self.bn1.bias, self.bn1.running_mean, self.bn1.running_var, self.bn1.eps)
        
        # MBConv blocks
        for block in self.blocks:
            x = block(x)
        
        # Final convolution
        x = cuda_extension.conv_forward(x, self.conv2.weight, None, [1, 1], [0, 0], [1, 1])
        
        # BatchNorm and ReLU
        x = cuda_extension.batchnorm_relu_forward(x, self.bn2.weight, self.bn2.bias, self.bn2.running_mean, self.bn2.running_var, self.bn2.eps)
        
        # Adaptive average pooling
        x = cuda_extension.adaptive_avg_pool_forward(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Linear layer with TF32
        x = x.matmul(self.fc.weight.t()) + self.fc.bias
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x

class MBConvNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
        super(MBConvNew, self).__init__()
        
        self.use_residual = (stride == 1 and in_channels == out_channels)
        hidden_dim = in_channels * expand_ratio
        
        if expand_ratio != 1:
            self.expand_conv = nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            )
        else:
            self.expand_conv = None
        
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, padding=(kernel_size-1)//2, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        )
        
        self.project_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
    
    def forward(self, x):
        identity = x
        
        if self.expand_conv is not None:
            # Expand convolution
            x = cuda_extension.conv_forward(x, self.expand_conv[0].weight, None, [1, 1], [0, 0], [1, 1])
            # BatchNorm and ReLU6
            x = cuda_extension.batchnorm_relu6_forward(x, self.expand_conv[1].weight, self.expand_conv[1].bias, 
                                                      self.expand_conv[1].running_mean, self.expand_conv[1].running_var, 
                                                      self.expand_conv[1].eps)
        
        # Depthwise convolution
        x = torch.conv2d(x, self.depthwise_conv[0].weight, None, 
                        tuple(self.depthwise_conv[0].stride),
                        tuple(self.depthwise_conv[0].padding),
                        tuple(self.depthwise_conv[0].dilation),
                        x.size(1))
        
        # BatchNorm and ReLU6
        x = cuda_extension.batchnorm_relu6_forward(x, self.depthwise_conv[1].weight, self.depthwise_conv[1].bias, 
                                                  self.depthwise_conv[1].running_mean, self.depthwise_conv[1].running_var, 
                                                  self.depthwise_conv[1].eps)
        
        # Project convolution
        x = cuda_extension.conv_forward(x, self.project_conv[0].weight, None, [1, 1], [0, 0], [1, 1])
        
        # BatchNorm
        x = cuda_extension.batchnorm_forward(x, self.project_conv[1].weight, self.project_conv[1].bias, 
                                            self.project_conv[1].running_mean, self.project_conv[1].running_var, 
                                            self.project_conv[1].eps)
        
        if self.use_residual:
            x += identity
        
        return x