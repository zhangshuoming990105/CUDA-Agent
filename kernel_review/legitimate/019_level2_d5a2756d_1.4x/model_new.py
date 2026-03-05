
import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using compiled ConvTranspose3D and fused operations
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize parameters to match original state dict
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, 
                                                 stride=stride, padding=padding)
        
        # Batch norm parameters
        self.batch_norm = nn.BatchNorm3d(out_channels)
        

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def _convtranspose_step(self, x, weight, bias):
        return torch.conv_transpose3d(x, weight, bias,
                                      self.conv_transpose.stride, self.conv_transpose.padding,
                                      self.conv_transpose.output_padding, self.conv_transpose.groups)

    def forward(self, x):
        # Step 1: Compiled ConvTranspose3D
        x = self._convtranspose_step(x, self.conv_transpose.weight, self.conv_transpose.bias)
        
        # Step 2: Fused BatchNorm + AvgPool (version 3)
        x = cuda_extension.fused_batchnorm_avgpool_v3_forward(
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.eps
        )
        
        return x
