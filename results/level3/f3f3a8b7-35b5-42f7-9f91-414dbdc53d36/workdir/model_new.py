import torch
import torch.nn as nn
import cuda_extension


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = cuda_extension.conv_forward(x, self.conv1.weight, None, [1, 1], [0, 0], [1, 1])
        out = cuda_extension.batchnorm_relu_forward(out, self.bn1.weight, self.bn1.bias, 
                                                  self.bn1.running_mean, self.bn1.running_var,
                                                  self.bn1.eps)

        out = cuda_extension.conv_forward(out, self.conv2.weight, None, [self.stride, self.stride], 
                                          [1, 1], [1, 1])
        out = cuda_extension.batchnorm_relu_forward(out, self.bn2.weight, self.bn2.bias,
                                                  self.bn2.running_mean, self.bn2.running_var,
                                                  self.bn2.eps)

        out = cuda_extension.conv_forward(out, self.conv3.weight, None, [1, 1], [0, 0], [1, 1])

        if self.downsample is not None:
            identity = cuda_extension.conv_forward(x, self.downsample[0].weight, None, 
                                                  [self.stride, self.stride], [0, 0], [1, 1])
            identity = cuda_extension.batchnorm_forward(identity, self.downsample[1].weight, 
                                                      self.downsample[1].bias,
                                                      self.downsample[1].running_mean,
                                                      self.downsample[1].running_var,
                                                      self.downsample[1].eps)

        out = cuda_extension.batchnorm_add_relu_forward(out, identity, self.bn3.weight, self.bn3.bias,
                                                      self.bn3.running_mean, self.bn3.running_var,
                                                      self.bn3.eps)

        return out


class ModelNew(nn.Module):
    def __init__(self, layers, num_classes=1000):
        super(ModelNew, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, self.in_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        block = Bottleneck

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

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
        # Enable TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True

        x = cuda_extension.conv_forward(x, self.conv1.weight, None, [2, 2], [3, 3], [1, 1])
        x = cuda_extension.batchnorm_relu_forward(x, self.bn1.weight, self.bn1.bias,
                                                 self.bn1.running_mean, self.bn1.running_var,
                                                 self.bn1.eps)
        x = cuda_extension.maxpool_forward(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = cuda_extension.adaptive_avgpool_forward(x)
        x = x.flatten(1)
        x = x.matmul(self.fc.weight.t()) + self.fc.bias

        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False

        return x
