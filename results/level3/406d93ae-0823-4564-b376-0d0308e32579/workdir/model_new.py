import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=3, bias=True, batch_first=False):
        super().__init__()
        
        # Create the GRU and ensure CuDNN is used
        self.gru = nn.GRU(input_size, hidden_size, num_layers, bias=True, bidirectional=True)

    def forward(self, x, h0):
        # Enable CuDNN and TF32 for best performance
        torch.backends.cudnn.enabled = True
        # torch.backends.cudnn.allow_tf32 = True
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Use CuDNN optimized GRU
        output, _ = self.gru(x, h0)
        
        # Disable for other operations
        torch.backends.cudnn.enabled = False
        # torch.backends.cudnn.allow_tf32 = False
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return output