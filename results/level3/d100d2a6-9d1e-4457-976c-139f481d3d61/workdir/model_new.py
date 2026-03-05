import torch
import torch.nn as nn
import cuda_extension

class InceptionModule(nn.Module):
    def __init__(self, in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj):
        super(InceptionModule, self).__init__()
        # Initialize parameters with same names as original
        self.branch1x1 = nn.Module()
        self.branch1x1.weight = nn.Parameter(torch.empty(out_1x1, in_channels, 1, 1))
        self.branch1x1.bias = nn.Parameter(torch.empty(out_1x1))
        
        self.branch3x3 = nn.Module()
        self.branch3x3._modules['0'] = nn.Module()  # First layer
        self.branch3x3._modules['0'].weight = nn.Parameter(torch.empty(reduce_3x3, in_channels, 1, 1))
        self.branch3x3._modules['0'].bias = nn.Parameter(torch.empty(reduce_3x3))
        self.branch3x3._modules['1'] = nn.Module()  # Second layer
        self.branch3x3._modules['1'].weight = nn.Parameter(torch.empty(out_3x3, reduce_3x3, 3, 3))
        self.branch3x3._modules['1'].bias = nn.Parameter(torch.empty(out_3x3))
        
        self.branch5x5 = nn.Module()
        self.branch5x5._modules['0'] = nn.Module()  # First layer
        self.branch5x5._modules['0'].weight = nn.Parameter(torch.empty(reduce_5x5, in_channels, 1, 1))
        self.branch5x5._modules['0'].bias = nn.Parameter(torch.empty(reduce_5x5))
        self.branch5x5._modules['1'] = nn.Module()  # Second layer
        self.branch5x5._modules['1'].weight = nn.Parameter(torch.empty(out_5x5, reduce_5x5, 5, 5))
        self.branch5x5._modules['1'].bias = nn.Parameter(torch.empty(out_5x5))
        
        self.branch_pool = nn.Module()
        self.branch_pool._modules['1'] = nn.Module()  # Only the convolution layer
        self.branch_pool._modules['1'].weight = nn.Parameter(torch.empty(pool_proj, in_channels, 1, 1))
        self.branch_pool._modules['1'].bias = nn.Parameter(torch.empty(pool_proj))
        
        # Initialize parameters
        nn.init.xavier_uniform_(self.branch1x1.weight)
        nn.init.zeros_(self.branch1x1.bias)
        
        nn.init.xavier_uniform_(self.branch3x3._modules['0'].weight)
        nn.init.zeros_(self.branch3x3._modules['0'].bias)
        nn.init.xavier_uniform_(self.branch3x3._modules['1'].weight)
        nn.init.zeros_(self.branch3x3._modules['1'].bias)
        
        nn.init.xavier_uniform_(self.branch5x5._modules['0'].weight)
        nn.init.zeros_(self.branch5x5._modules['0'].bias)
        nn.init.xavier_uniform_(self.branch5x5._modules['1'].weight)
        nn.init.zeros_(self.branch5x5._modules['1'].bias)
        
        nn.init.xavier_uniform_(self.branch_pool._modules['1'].weight)
        nn.init.zeros_(self.branch_pool._modules['1'].bias)
        
    def forward(self, x):
        # 1x1 convolution branch
        branch1x1 = cuda_extension.conv_forward(
            x, self.branch1x1.weight, self.branch1x1.bias,
            stride=[1, 1], padding=[0, 0], dilation=[1, 1]
        )
        
        # 3x3 convolution branch - note: original model doesn't apply relu in branches
        branch3x3_reduce = cuda_extension.conv_forward(
            x, self.branch3x3._modules['0'].weight, self.branch3x3._modules['0'].bias,
            stride=[1, 1], padding=[0, 0], dilation=[1, 1]
        )
        branch3x3 = cuda_extension.conv_forward(
            branch3x3_reduce, self.branch3x3._modules['1'].weight, self.branch3x3._modules['1'].bias,
            stride=[1, 1], padding=[1, 1], dilation=[1, 1]
        )
        
        # 5x5 convolution branch - note: original model doesn't apply relu in branches
        branch5x5_reduce = cuda_extension.conv_forward(
            x, self.branch5x5._modules['0'].weight, self.branch5x5._modules['0'].bias,
            stride=[1, 1], padding=[0, 0], dilation=[1, 1]
        )
        branch5x5 = cuda_extension.conv_forward(
            branch5x5_reduce, self.branch5x5._modules['1'].weight, self.branch5x5._modules['1'].bias,
            stride=[1, 1], padding=[2, 2], dilation=[1, 1]
        )
        
        # Max pooling branch
        branch_pool = torch.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        branch_pool = cuda_extension.conv_forward(
            branch_pool, self.branch_pool._modules['1'].weight, self.branch_pool._modules['1'].bias,
            stride=[1, 1], padding=[0, 0], dilation=[1, 1]
        )
        
        # Concatenate outputs
        outputs = [branch1x1, branch3x3, branch5x5, branch_pool]
        result = torch.cat(outputs, dim=1)
        
        return result

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        # Initialize parameters with same names as original
        self.conv1 = nn.Module()
        self.conv1.weight = nn.Parameter(torch.empty(64, 3, 7, 7))
        self.conv1.bias = nn.Parameter(torch.empty(64))
        
        self.conv2 = nn.Module()
        self.conv2.weight = nn.Parameter(torch.empty(64, 64, 1, 1))
        self.conv2.bias = nn.Parameter(torch.empty(64))
        
        self.conv3 = nn.Module()
        self.conv3.weight = nn.Parameter(torch.empty(192, 64, 3, 3))
        self.conv3.bias = nn.Parameter(torch.empty(192))
        
        # Inception modules
        self.inception3a = InceptionModule(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = InceptionModule(256, 128, 128, 192, 32, 96, 64)
        self.inception4a = InceptionModule(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = InceptionModule(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = InceptionModule(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = InceptionModule(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = InceptionModule(528, 256, 160, 320, 32, 128, 128)
        self.inception5a = InceptionModule(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = InceptionModule(832, 384, 192, 384, 48, 128, 128)
        
        self.fc = nn.Module()
        self.fc.weight = nn.Parameter(torch.empty(num_classes, 1024))
        self.fc.bias = nn.Parameter(torch.empty(num_classes))
        
        # Initialize parameters
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.zeros_(self.conv1.bias)
        
        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        
        nn.init.xavier_uniform_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)
        
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        
    def forward(self, x):
        # Enable TensorFloat32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # conv1 + fused relu + maxpool
        x = cuda_extension.conv_forward(
            x, self.conv1.weight, self.conv1.bias,
            stride=[2, 2], padding=[3, 3], dilation=[1, 1]
        )
        # Use fused kernel for relu + maxpool
        x = cuda_extension.fused_relu_maxpool_forward(x)
        
        # conv2 + relu
        x = cuda_extension.conv_forward(
            x, self.conv2.weight, self.conv2.bias,
            stride=[1, 1], padding=[0, 0], dilation=[1, 1]
        )
        x = torch.relu(x)
        
        # conv3 + relu + maxpool
        x = cuda_extension.conv_forward(
            x, self.conv3.weight, self.conv3.bias,
            stride=[1, 1], padding=[1, 1], dilation=[1, 1]
        )
        x = torch.relu(x)
        x = torch.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        
        # Inception modules
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = torch.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        
        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        x = self.inception4e(x)
        x = torch.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        
        x = self.inception5a(x)
        x = self.inception5b(x)
        
        # Avg pool + flatten + fc
        x = torch.mean(x, dim=(2, 3), keepdim=True)
        x = x.view(x.size(0), -1)
        x = x.matmul(self.fc.weight.t()) + self.fc.bias
        
        # Disable TensorFloat32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x