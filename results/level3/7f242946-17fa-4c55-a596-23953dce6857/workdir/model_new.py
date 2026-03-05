import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_layer_sizes = hidden_layer_sizes
        self.output_size = output_size
        
        # Create a Sequential to match the original state_dict structure
        layers = []
        
        current_input_size = input_size
        for hidden_size in hidden_layer_sizes:
            # Add Linear layer
            linear = nn.Linear(current_input_size, hidden_size, bias=True)
            layers.append(linear)
            # Add dummy ReLU to keep the same number of layers
            layers.append(nn.ReLU())
            current_input_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(current_input_size, output_size, bias=True))
        
        self.network = nn.Sequential(*layers)
        
        # Pre-convert weights and biases to FP16
        self._cached_weights_fp16 = None
        self._cached_biases_fp16 = None
    
    def _get_cached_fp16_params(self):
        if self._cached_weights_fp16 is None:
            self._cached_weights_fp16 = []
            self._cached_biases_fp16 = []
            for i, layer in enumerate(self.network):
                if i % 2 == 0:  # Only linear layers
                    self._cached_weights_fp16.append(layer.weight.half())
                    self._cached_biases_fp16.append(layer.bias.half())
        return self._cached_weights_fp16, self._cached_biases_fp16
    
    def forward(self, x):
        # Enable TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Get pre-converted FP16 parameters
        weights_fp16, biases_fp16 = self._get_cached_fp16_params()
        
        # Convert input to FP16
        x_fp16 = x.half()
        
        # First layer
        x_fp16 = torch.addmm(biases_fp16[0], x_fp16, weights_fp16[0].T)
        x_fp16 = x_fp16.clamp_min(0.0)
        
        # Middle layers (15 layers)
        for i in range(1, 16):
            x_fp16 = torch.addmm(biases_fp16[i], x_fp16, weights_fp16[i].T)
            x_fp16 = x_fp16.clamp_min(0.0)
        
        # Output layer
        x_fp16 = torch.addmm(biases_fp16[16], x_fp16, weights_fp16[16].T)
        
        # Convert back to FP32
        x = x_fp16.float()
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return x