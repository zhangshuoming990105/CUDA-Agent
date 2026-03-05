import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    A 3D convolutional transpose layer followed by fused Batch Normalization and subtraction.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.batch_norm = nn.BatchNorm3d(out_channels)
        
    def forward(self, x):
        # Enable TF32 for faster matrix operations
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use torch's functional API directly with TF32
        x = torch.conv_transpose3d(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
            self.conv_transpose.groups
        )
        
        # Batch normalization
        inv_std = torch.rsqrt(self.batch_norm.running_var + self.batch_norm.eps).view(1, -1, 1, 1, 1)
        gamma = self.batch_norm.weight.view(1, -1, 1, 1, 1)
        beta = self.batch_norm.bias.view(1, -1, 1, 1, 1)
        mean = self.batch_norm.running_mean.view(1, -1, 1, 1, 1)
        
        x = gamma * (x - mean) * inv_std + beta
        
        # Subtract mean along spatial dimensions
        spatial_mean = x.mean(dim=(2, 3, 4), keepdim=True)
        x = x - spatial_mean
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
