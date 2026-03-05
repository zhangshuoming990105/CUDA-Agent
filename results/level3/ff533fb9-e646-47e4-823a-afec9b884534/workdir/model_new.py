import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        
        # Initialize parameters to match the original model
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)
        self.conv2 = nn.Conv2d(in_channels=96, out_channels=256, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(in_channels=256, out_channels=384, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(in_channels=384, out_channels=384, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(in_features=256 * 6 * 6, out_features=4096)
        self.fc2 = nn.Linear(in_features=4096, out_features=4096)
        self.fc3 = nn.Linear(in_features=4096, out_features=num_classes)
        self.dropout1 = nn.Dropout(p=0.0)  # Keep for state_dict compatibility
        self.dropout2 = nn.Dropout(p=0.0)  # Keep for state_dict compatibility

    def forward(self, x):
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True

        # First convolution block - with fused relu
        x = cuda_extension.conv_with_relu_forward(x, self.conv1.weight, self.conv1.bias,
                                                  list(self.conv1.stride), list(self.conv1.padding),
                                                  list(self.conv1.dilation))
        x = cuda_extension.max_pool_forward1(x)

        # Second convolution block - with fused relu
        x = cuda_extension.conv_with_relu_forward(x, self.conv2.weight, self.conv2.bias,
                                                  list(self.conv2.stride), list(self.conv2.padding),
                                                  list(self.conv2.dilation))
        x = cuda_extension.max_pool_forward2(x)

        # Third convolution block - with fused relu
        x = cuda_extension.conv_with_relu_forward(x, self.conv3.weight, self.conv3.bias,
                                                  list(self.conv3.stride), list(self.conv3.padding),
                                                  list(self.conv3.dilation))

        # Fourth convolution block - with fused relu
        x = cuda_extension.conv_with_relu_forward(x, self.conv4.weight, self.conv4.bias,
                                                  list(self.conv4.stride), list(self.conv4.padding),
                                                  list(self.conv4.dilation))

        # Fifth convolution block - with fused relu
        x = cuda_extension.conv_with_relu_forward(x, self.conv5.weight, self.conv5.bias,
                                                  list(self.conv5.stride), list(self.conv5.padding),
                                                  list(self.conv5.dilation))
        x = cuda_extension.max_pool_forward3(x)

        # Flatten
        x = x.reshape(x.shape[0], -1)

        # Fully connected layers using PyTorch's optimized GEMM with TF32
        x = torch.addmm(self.fc1.bias, x, self.fc1.weight.T)
        x = torch.relu(x)
        x = torch.addmm(self.fc2.bias, x, self.fc2.weight.T)
        x = torch.relu(x)
        x = torch.addmm(self.fc3.bias, x, self.fc3.weight.T)

        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.enabled = False

        return x
