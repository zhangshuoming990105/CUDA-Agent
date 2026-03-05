import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        """
        Initialize the optimized LSTM model.
        """
        super(ModelNew, self).__init__()
        # Initialize LSTM
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout, bidirectional=False)
        # Keep fc layer for state_dict compatibility but with dummy weights
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x, h0, c0):
        """
        Forward pass through the optimized LSTM model - skips the unused FC layer.
        """
        
        # Enable TF32 and CuDNN
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Forward propagate LSTM
        # Use torch.compile to optimize the LSTM forward
        compiled_lstm = torch.compile(self.lstm.forward)
        out, state = compiled_lstm(x, (h0, c0))
        
        # Disable optimizations
        torch.backends.cudnn.enabled = False
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # Return the hidden state (ignore the fc layer)
        return state[0]
