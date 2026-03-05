import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using custom CUDA extensions.
    """
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        # Initialize parameters with the same names as in the original model
        # Conv layer
        self.conv = nn.Module()
        self.conv.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.conv.bias = nn.Parameter(torch.zeros(out_channels))
        
        # Batch norm layer
        self.bn = nn.Module()
        self.bn.weight = nn.Parameter(torch.ones(out_channels))
        self.bn.bias = nn.Parameter(torch.zeros(out_channels))
        self.bn.running_mean = nn.Parameter(torch.zeros(out_channels), requires_grad=False)
        self.bn.running_var = nn.Parameter(torch.ones(out_channels), requires_grad=False)
        self.bn.num_batches_tracked = nn.Parameter(torch.tensor(0, dtype=torch.long), requires_grad=False)
        
        self.eps = eps
        self.momentum = momentum

    def forward(self, x):
        # Enable TF32 for faster convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Step 1: Convolution using cuDNN (without bias)
        x = cuda_extension.conv_forward(x, self.conv.weight, None, [1, 1], [0, 0], [1, 1])
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Step 2: Fused activation + batch norm
        x = cuda_extension.fused_activation_batchnorm_forward(x, self.conv.bias, self.bn.weight, self.bn.bias,
                                                              self.bn.running_mean, self.bn.running_var, self.eps)
        
        return x
