import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        
        # Compile the transposed convolution
        self._conv_transpose_func = torch.compile(torch.conv_transpose3d)

    def forward(self, x):
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Use PyTorch's compiled transposed convolution without bias
        x = self._conv_transpose_func(x, self.conv_transpose.weight, None, 
                                      self.conv_transpose.stride, self.conv_transpose.padding,
                                      self.conv_transpose.output_padding, self.conv_transpose.groups)
        
        # Use fused kernel for bias addition, softmax and sigmoid
        if self.conv_transpose.bias is not None:
            x = cuda_extension.fused_softmax_sigmoid_forward(x, self.conv_transpose.bias)
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
