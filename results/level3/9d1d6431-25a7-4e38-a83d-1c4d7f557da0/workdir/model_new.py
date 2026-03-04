import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, input_size, layer_sizes, output_size):
        super(ModelNew, self).__init__()
        
        # Initialize parameters - we'll rename them later to match original
        self.fc1_weight = nn.Parameter(torch.randn(layer_sizes[0], input_size))
        self.fc1_bias = nn.Parameter(torch.zeros(layer_sizes[0]))
        self.fc2_weight = nn.Parameter(torch.randn(layer_sizes[1], layer_sizes[0]))
        self.fc2_bias = nn.Parameter(torch.zeros(layer_sizes[1]))
        self.fc3_weight = nn.Parameter(torch.randn(output_size, layer_sizes[1]))
        self.fc3_bias = nn.Parameter(torch.zeros(output_size))

    def load_state_dict(self, state_dict):
        # Rename keys to match
        new_state_dict = {}
        new_state_dict['fc1_weight'] = state_dict['network.0.weight']
        new_state_dict['fc1_bias'] = state_dict['network.0.bias']
        new_state_dict['fc2_weight'] = state_dict['network.2.weight']
        new_state_dict['fc2_bias'] = state_dict['network.2.bias']
        new_state_dict['fc3_weight'] = state_dict['network.4.weight']
        new_state_dict['fc3_bias'] = state_dict['network.4.bias']
        super().load_state_dict(new_state_dict)

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # Enable TF32
        torch.set_float32_matmul_precision('high')
        
        # Use torch.addmm for efficient matrix multiply + bias
        x = torch.addmm(self.fc1_bias, x, self.fc1_weight.T)
        x = torch.clamp_min(x, 0.0)  # ReLU
        
        x = torch.addmm(self.fc2_bias, x, self.fc2_weight.T)
        x = torch.clamp_min(x, 0.0)  # ReLU
        
        x = torch.addmm(self.fc3_bias, x, self.fc3_weight.T)
        
        # Reset to default
        torch.set_float32_matmul_precision('medium')
        
        return x