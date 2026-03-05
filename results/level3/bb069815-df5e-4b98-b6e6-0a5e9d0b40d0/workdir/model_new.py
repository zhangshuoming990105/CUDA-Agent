import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        super().__init__()
        # Initialize parameters with the same names as original model
        self.fc = nn.Linear(hidden_size * 2, output_size)
        
        # LSTM initialization
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout, bidirectional=True)

    def forward(self, x, h0, c0):
        # Enable cuDNN and TF32
        torch.backends.cudnn.enabled = True
        # torch.backends.cudnn.allow_tf32 = True
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Forward propagate LSTM using cuDNN
        out, _ = self.lstm(x, (h0, c0))
        
        # Get last time step output
        last_out = out[:, -1, :]
        
        # Apply linear layer
        out = torch.matmul(last_out, self.fc.weight.transpose(0, 1)) + self.fc.bias
        
        # Disable cuDNN and TF32
        torch.backends.cudnn.enabled = False
        # torch.backends.cudnn.allow_tf32 = False
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return out