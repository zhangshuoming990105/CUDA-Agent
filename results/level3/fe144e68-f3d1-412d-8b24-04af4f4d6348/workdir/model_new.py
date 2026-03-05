import torch
import torch.nn as nn
import cuda_extension

class BatchNorm2D(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        # Initialize parameters to match PyTorch's BatchNorm
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.running_mean = nn.Parameter(torch.zeros(num_features), requires_grad=False)
        self.running_var = nn.Parameter(torch.ones(num_features), requires_grad=False)
        self.num_batches_tracked = nn.Parameter(torch.tensor(0, dtype=torch.long), requires_grad=False)

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Create a sequential to preserve the same state_dict structure
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            BatchNorm2D(out_channels),
            nn.Identity(),  # Placeholder for softmax
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            BatchNorm2D(out_channels),
            nn.Identity()   # Placeholder for softmax
        )

    def forward(self, x):
        # Enable TF32 for faster convolutions
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # First convolution using cuDNN
        conv1_weight = self.double_conv[0].weight
        conv1_bias = self.double_conv[0].bias
        x = cuda_extension.conv_forward(x, conv1_weight, conv1_bias, [1, 1], [1, 1], [1, 1])
        
        # Use fused batchnorm + softmax
        bn1 = self.double_conv[1]
        x = cuda_extension.fused_batchnorm_softmax_forward(
            x, bn1.weight, bn1.bias, bn1.running_mean, bn1.running_var, bn1.eps
        )
        
        # Second convolution using cuDNN
        conv2_weight = self.double_conv[3].weight
        conv2_bias = self.double_conv[3].bias
        x = cuda_extension.conv_forward(x, conv2_weight, conv2_bias, [1, 1], [1, 1], [1, 1])
        
        # Use fused batchnorm + softmax
        bn2 = self.double_conv[4]
        x = cuda_extension.fused_batchnorm_softmax_forward(
            x, bn2.weight, bn2.bias, bn2.running_mean, bn2.running_var, bn2.eps
        )
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, features):
        """
        :param in_channels: Number of input channels
        :param out_channels: Number of output channels
        :param features: Number of base features (will be doubled in each layer)
        """
        super(ModelNew, self).__init__()
        self.encoder1 = DoubleConv(in_channels, features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # Keep pool layers to preserve state_dict
        self.encoder2 = DoubleConv(features, features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = DoubleConv(features * 2, features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4 = DoubleConv(features * 4, features * 8)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = DoubleConv(features * 8, features * 16)

        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = DoubleConv(features * 16, features * 8)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = DoubleConv(features * 8, features * 4)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = DoubleConv(features * 4, features * 2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = DoubleConv(features * 2, features)

        self.final_conv = nn.Conv2d(features, out_channels, kernel_size=1)

    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, in_channels, height, width)
        :return: Output tensor, shape (batch_size, out_channels, height, width)
        """
        # Enable TF32 globally for this forward pass
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(torch.max_pool2d(enc1, kernel_size=2, stride=2))
        enc3 = self.encoder3(torch.max_pool2d(enc2, kernel_size=2, stride=2))
        enc4 = self.encoder4(torch.max_pool2d(enc3, kernel_size=2, stride=2))

        bottleneck = self.bottleneck(torch.max_pool2d(enc4, kernel_size=2, stride=2))

        # Upconvolutions using PyTorch's optimized implementation with TF32
        dec4 = torch.conv_transpose2d(bottleneck, self.upconv4.weight, self.upconv4.bias, [2, 2], [0, 0], [0, 0], 1)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        
        dec3 = torch.conv_transpose2d(dec4, self.upconv3.weight, self.upconv3.bias, [2, 2], [0, 0], [0, 0], 1)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        
        dec2 = torch.conv_transpose2d(dec3, self.upconv2.weight, self.upconv2.bias, [2, 2], [0, 0], [0, 0], 1)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        
        dec1 = torch.conv_transpose2d(dec2, self.upconv1.weight, self.upconv1.bias, [2, 2], [0, 0], [0, 0], 1)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        # Final convolution using cuDNN
        output = cuda_extension.conv_forward(dec1, self.final_conv.weight, self.final_conv.bias, [1, 1], [0, 0], [1, 1])
        
        # Disable TF32 globally
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output
