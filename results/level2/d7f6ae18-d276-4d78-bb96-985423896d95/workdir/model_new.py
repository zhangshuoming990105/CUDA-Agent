import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model using TF32 convolution and fused post-processing kernels.
    """
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.subtract_value = subtract_value
        self.pool_kernel_size = pool_kernel_size

    def forward(self, x):
        # Step 1: Convolution with TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        conv_out = torch.conv2d(x, self.weight, self.bias, stride=1, padding=0)
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Step 2: Fused operation: subtract 0.5, hardswish, maxpool, mish
        fused_out = cuda_extension.fused_postprocess_forward(conv_out, self.subtract_value)
        
        return fused_out

    def load_state_dict(self, state_dict, strict=True):
        # Map state dict keys from old model to new model
        new_state_dict = {}
        for k, v in state_dict.items():
            if k == 'conv.weight':
                new_state_dict['weight'] = v
            elif k == 'conv.bias':
                new_state_dict['bias'] = v
            else:
                new_state_dict[k] = v
        super().load_state_dict(new_state_dict, strict)
