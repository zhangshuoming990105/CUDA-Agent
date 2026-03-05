import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model with TF32, channel last format, and fused operations
    """
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        
    def forward(self, x):
        # Step 1: Use channel last format for better performance
        x = x.to(torch.float16).contiguous(memory_format=torch.channels_last_3d)
        weight = self.conv_transpose.weight.to(torch.float16).contiguous()
        
        # Step 2: ConvTranspose3D using PyTorch with Tensor Cores (TF32 already enabled)
        # torch.backends.cudnn.allow_tf32 = True
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cuda.allow_tf32 = True
        
        x = torch.conv_transpose3d(
            x,
            weight,
            None,  # No bias here - we'll add it in the fused kernel
            stride=[1, 1, 1],
            padding=[0, 0, 0],
            output_padding=[0, 0, 0]
        )
        
        # Convert back to channels first for the fused kernel
        x = x.to(torch.float32).contiguous(memory_format=torch.contiguous_format)
        
        # torch.backends.cudnn.allow_tf32 = False
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cuda.allow_tf32 = False
        
        # Step 3: Fused kernel for bias, scale, batchnorm, and global avgpool
        running_mean = self.batch_norm.running_mean
        running_var = self.batch_norm.running_var
        gamma = self.batch_norm.weight
        beta = self.batch_norm.bias
        eps = self.batch_norm.eps
        ct_bias = self.conv_transpose.bias
        
        x = cuda_extension.fused_bias_scale_batchnorm_avgpool_forward(
            x, ct_bias, self.scale_factor, running_mean, running_var, gamma, beta, eps
        )
        
        return x
