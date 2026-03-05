import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size):
        """
        :param input_size: The number of input features
        :param hidden_layer_sizes: A list of ints containing the sizes of each hidden layer
        :param output_size: The number of output features
        """
        super(ModelNew, self).__init__()
        
        # Initialize parameters with the same names as in the original model
        self.network = nn.ModuleList()
        current_input_size = input_size
        
        for hidden_size in hidden_layer_sizes:
            linear_layer = nn.Linear(current_input_size, hidden_size)
            self.network.append(linear_layer)
            # Add dummy ReLU to preserve the same number of layers
            self.network.append(nn.Identity())
            current_input_size = hidden_size
        
        self.network.append(nn.Linear(current_input_size, output_size))

    def forward(self, x):
        """
        :param x: The input tensor, shape (batch_size, input_size)
        :return: The output tensor, shape (batch_size, output_size)
        """
        # Enable TF32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cuda.allow_tf32_reduced_precision_reduction = True
        
        # Iterate through layers, skipping the dummy ReLU layers
        for i, layer in enumerate(self.network):
            if isinstance(layer, nn.Linear):
                # Use fused matrix multiplication + bias addition
                x = torch.addmm(layer.bias, x, layer.weight.T)
                # Apply ReLU after the first two linear layers (indices 0 and 2)
                if i < len(self.network) - 1:
                    # Fuse ReLU with the previous operation
                    x = x.clamp_min(0.0)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cuda.allow_tf32_reduced_precision_reduction = False
        
        return x
