import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Initialize the optimized Vanilla RNN model.
        """
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Initialize parameters with the same names as the original model
        self.i2h = nn.Module()
        self.i2h.weight = nn.Parameter(torch.randn(hidden_size, input_size + hidden_size))
        self.i2h.bias = nn.Parameter(torch.zeros(hidden_size))
        
        self.h2o = nn.Module()
        self.h2o.weight = nn.Parameter(torch.randn(output_size, hidden_size))
        self.h2o.bias = nn.Parameter(torch.zeros(output_size))
        
        # Keep hidden state as an attribute
        self.hidden = None

    def forward(self, x: torch.Tensor, initial_hidden=None) -> torch.Tensor:
        """
        Forward pass of the optimized Vanilla RNN.
        """
        # Enable TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        if initial_hidden is not None:
            self.hidden = initial_hidden
        else:
            # Initialize hidden state if not provided
            if self.hidden is None or self.hidden.device != x.device or self.hidden.shape != (256, self.hidden_size):
                self.hidden = torch.zeros(256, self.hidden_size, device=x.device)
        
        # Concatenate x and hidden in one dimension
        combined = torch.cat((x, self.hidden), dim=1)
        
        # Calculate i2h output
        h_new = torch.addmm(self.i2h.bias, combined, self.i2h.weight.T, beta=1, alpha=1)
        h_new = h_new.tanh()
        
        # Update hidden state
        self.hidden = h_new
        
        # Calculate h2o output
        output = torch.addmm(self.h2o.bias, h_new, self.h2o.weight.T, beta=1, alpha=1)
        
        # Disable TensorFloat32
        # torch.backends.cuda.matmul.allow_tf32 = False
        return output
