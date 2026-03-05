import torch
import torch.nn as nn


class ModelNew(nn.Module):

    def __init__(self, num_classes=1000):
        super().__init__()
        # Initialize parameters to match the original model
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Enable TF32 and use float16 for the convolution
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        
        # Use mixed precision for the convolution
        x_fp16 = x.half()
        weight_fp16 = self.conv1.weight.half()
        bias_fp16 = self.conv1.bias.half()
        
        output_fp16 = torch.ops.aten.conv2d(
            x_fp16, 
            weight_fp16, 
            bias_fp16, 
            (4, 4), 
            (2, 2), 
            (1, 1), 
            1
        )
        
        # Convert back to float32
        output = output_fp16.float()
        
        # Disable features
        torch.backends.cudnn.enabled = False
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return output
