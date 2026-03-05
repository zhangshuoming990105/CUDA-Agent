import torch
import torch.nn as nn
import cuda_extension


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = cuda_extension.conv_forward(x, self.conv1.weight, None, [self.conv1.stride[0], self.conv1.stride[1]],
                                          [self.conv1.padding[0], self.conv1.padding[1]],
                                          [self.conv1.dilation[0], self.conv1.dilation[1]])
        out = cuda_extension.batch_norm_forward(out, self.bn1.weight, self.bn1.bias, self.bn1.running_mean,
                                                self.bn1.running_var, self.bn1.eps, self.training)
        out = cuda_extension.relu_forward(out)

        out = cuda_extension.conv_forward(out, self.conv2.weight, None, [self.conv2.stride[0], self.conv2.stride[1]],
                                          [self.conv2.padding[0], self.conv2.padding[1]],
                                          [self.conv2.dilation[0], self.conv2.dilation[1]])
        out = cuda_extension.batch_norm_forward(out, self.bn2.weight, self.bn2.bias, self.bn2.running_mean,
                                                self.bn2.running_var, self.bn2.eps, self.training)

        if self.downsample is not None:
            identity = cuda_extension.conv_forward(x, self.downsample[0].weight, None,
                                                  [self.downsample[0].stride[0], self.downsample[0].stride[1]],
                                                  [self.downsample[0].padding[0], self.downsample[0].padding[1]],
                                                  [self.downsample[0].dilation[0], self.downsample[0].dilation[1]])
            identity = cuda_extension.batch_norm_forward(identity, self.downsample[1].weight, self.downsample[1].bias,
                                                       self.downsample[1].running_mean, self.downsample[1].running_var,
                                                       self.downsample[1].eps, self.training)

        out += identity
        out = cuda_extension.relu_forward(out)

        return out


class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        # Enable TF32 for all operations
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        
        x = cuda_extension.conv_forward(x, self.conv1.weight, None, [self.conv1.stride[0], self.conv1.stride[1]],
                                       [self.conv1.padding[0], self.conv1.padding[1]],
                                       [self.conv1.dilation[0], self.conv1.dilation[1]])
        x = cuda_extension.batch_norm_forward(x, self.bn1.weight, self.bn1.bias, self.bn1.running_mean,
                                              self.bn1.running_var, self.bn1.eps, self.training)
        x = cuda_extension.relu_forward(x)
        x = cuda_extension.max_pool_forward(x, 3, 2, 1)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = cuda_extension.adaptive_avg_pool_forward(x)
        x = x.flatten(1)
        
        # Use PyTorch's optimized linear layer
        x = torch.matmul(x, self.fc.weight.transpose(0, 1)) + self.fc.bias
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False

        return x
