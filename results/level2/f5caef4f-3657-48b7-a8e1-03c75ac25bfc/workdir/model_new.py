
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    """
    Optimized model using PyTorch's operations fused and compiled with mixed precision
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super(ModelNew, self).__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale

    @torch.compile(backend='inductor', options={'max_autotune': True})
    @torch.autocast(device_type='cuda', dtype=torch.float16)
    def forward(self, x):
        # Enable TF32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        
        # Use PyTorch's transposed convolution (uses Tensor Cores)
        x = torch.conv_transpose2d(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias, 
            self.conv_transpose.stride, 
            self.conv_transpose.padding, 
            self.conv_transpose.output_padding, 
            self.conv_transpose.groups
        )
        
        # Fuse Mish, add, Hardtanh, and scale
        # Mish: y = x * tanh(log(1 + exp(x)))
        exp_val = torch.exp(torch.clamp(x, -60.0, 60.0))  # Prevent overflow
        log_val = torch.log1p(exp_val)
        tanh_val = torch.tanh(log_val)
        x = x * tanh_val
        
        x += self.add_value
        x = torch.clamp(x, -1.0, 1.0)
        x *= self.scale
        
        # Disable TF32 to restore default behavior
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.enabled = False
        
        return x.to(torch.float32)
