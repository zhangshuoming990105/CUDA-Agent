import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=3, bias=True, batch_first=False):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, bias, batch_first, dropout=0, bidirectional=False)
        
    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x, h0):
        # Enable cuDNN and TF32
        torch.backends.cudnn.enabled = True
        # torch.backends.cudnn.allow_tf32 = True
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Flatten parameters for better performance
        self.gru.flatten_parameters()
        
        # Use PyTorch's optimized GRU
        output, h_n = self.gru(x, h0)
        
        # Disable cuDNN and TF32
        torch.backends.cudnn.enabled = False
        # torch.backends.cudnn.allow_tf32 = False
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return output