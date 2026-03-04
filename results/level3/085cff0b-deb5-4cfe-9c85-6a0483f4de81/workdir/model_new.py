import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Initialize the optimized Vanilla RNN model using float16 and Tensor Cores.
        
        :param input_size: The number of input features (int).
        :param hidden_size: The size of the hidden state (int).
        :param output_size: The number of output features (int).
        """
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Preserve original structure for state_dict compatibility
        self.i2h = nn.Linear(input_size + hidden_size, hidden_size)
        self.h2o = nn.Linear(hidden_size, output_size)
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using float16 and Tensor Cores for faster matrix multiplication.
        
        :param x: Input tensor of shape (seq_len, batch_size, input_size)
        :param h0: Initial hidden state tensor of shape (batch_size, hidden_size)
        :return: Output tensor of shape (seq_len, batch_size, output_size)
        """
        seq_len, batch_size, input_size = x.size()
        
        # Use float16 for faster matrix multiplication with Tensor Cores
        x_fp16 = x.half()
        h0_fp16 = h0.half()
        
        # Get weights in float16
        w_i2h_fp16 = self.i2h.weight.half()
        b_i2h_fp16 = self.i2h.bias.half()
        w_h2o_fp16 = self.h2o.weight.half()
        b_h2o_fp16 = self.h2o.bias.half()
        
        # Split weights into input and hidden parts
        w_ih_fp16 = w_i2h_fp16[:, :input_size]
        w_hh_fp16 = w_i2h_fp16[:, input_size:]
        
        outputs = []
        hidden = h0_fp16
        
        for t in range(seq_len):
            # Linear layers using batch matrix multiplication in float16
            ih = x_fp16[t] @ w_ih_fp16.T
            hh = hidden @ w_hh_fp16.T
            hidden = torch.tanh(ih + hh + b_i2h_fp16)
            outputs.append(hidden @ w_h2o_fp16.T + b_h2o_fp16)
        
        # Stack outputs and convert back to float32
        output = torch.stack(outputs, dim=0).float()
        
        return output
