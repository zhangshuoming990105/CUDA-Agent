import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        """
        Optimized EfficientNetB1 architecture using cuDNN for convolutions
        and custom kernel for depthwise convolutions.
        Preserves original state dict structure.
        """
        super(ModelNew, self).__init__()
        
        # Initial convolutional layer
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        
        # MBConv blocks - use same structure as original for state dict compatibility
        self.mbconv1 = self._make_mbconv_block(32, 16, 1, 1)
        self.mbconv2 = self._make_mbconv_block(16, 24, 2, 6)
        self.mbconv3 = self._make_mbconv_block(24, 40, 2, 6)
        self.mbconv4 = self._make_mbconv_block(40, 80, 2, 6)
        self.mbconv5 = self._make_mbconv_block(80, 112, 1, 6)
        self.mbconv6 = self._make_mbconv_block(112, 192, 2, 6)
        self.mbconv7 = self._make_mbconv_block(192, 320, 1, 6)
        
        # Final convolutional layer
        self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(1280)
        
        # Fully connected layer
        self.fc = nn.Linear(1280, num_classes)

    def _make_mbconv_block(self, in_channels, out_channels, stride, expand_ratio):
        """
        Creates a MBConv block that preserves the original state dict structure.
        """
        hidden_dim = round(in_channels * expand_ratio)
        return nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),  # Keep for state dict, but we'll use custom activation
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),  # Keep for state dict, but we'll use custom activation
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        """
        Forward pass of the optimized EfficientNetB1 model.
        Enables TF32 for faster matrix operations.
        """
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Initial convolution using cuDNN
        x = cuda_extension.conv_forward(x, self.conv1.weight, None, [2, 2], [1, 1], [1, 1])
        
        # BatchNorm + ReLU
        x = cuda_extension.batchnorm_relu_forward(x, self.bn1.weight, self.bn1.bias, 
                                                 self.bn1.running_mean, self.bn1.running_var, self.bn1.eps)
        
        # Process each MBConv block
        for mbconv in [self.mbconv1, self.mbconv2, self.mbconv3, self.mbconv4, 
                      self.mbconv5, self.mbconv6, self.mbconv7]:
            # First 1x1 convolution using cuDNN
            x = cuda_extension.conv_forward(x, mbconv[0].weight, None, [1, 1], [0, 0], [1, 1])
            
            # BatchNorm + ReLU6
            x = cuda_extension.batchnorm_relu6_forward(x, mbconv[1].weight, mbconv[1].bias,
                                                      mbconv[1].running_mean, mbconv[1].running_var, mbconv[1].eps)
            
            # Depthwise convolution using custom kernel
            stride = mbconv[3].stride[0]  # Stride is same for h and w
            x = cuda_extension.depthwise_conv_3x3_forward(x, mbconv[3].weight, stride, 1)
            
            # BatchNorm + ReLU6
            x = cuda_extension.batchnorm_relu6_forward(x, mbconv[4].weight, mbconv[4].bias,
                                                      mbconv[4].running_mean, mbconv[4].running_var, mbconv[4].eps)
            
            # Last 1x1 convolution using cuDNN
            x = cuda_extension.conv_forward(x, mbconv[6].weight, None, [1, 1], [0, 0], [1, 1])
            
            # BatchNorm
            x = cuda_extension.batchnorm_forward(x, mbconv[7].weight, mbconv[7].bias,
                                                 mbconv[7].running_mean, mbconv[7].running_var, mbconv[7].eps)
        
        # Final 1x1 convolution using cuDNN with TF32
        x = cuda_extension.conv_forward(x, self.conv2.weight, None, [1, 1], [0, 0], [1, 1])
        
        # BatchNorm + ReLU
        x = cuda_extension.batchnorm_relu_forward(x, self.bn2.weight, self.bn2.bias,
                                                  self.bn2.running_mean, self.bn2.running_var, self.bn2.eps)
        
        # Adaptive Average Pooling and Flatten in one step
        x = x.mean(dim=(2, 3))
        
        # Linear layer using matrix multiplication with TF32
        x = x.matmul(self.fc.weight.transpose(0, 1)) + self.fc.bias
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
