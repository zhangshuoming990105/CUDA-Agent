import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        super(ModelNew, self).__init__()
        self.num_layers = num_layers
        self.num_input_features = num_input_features
        self.growth_rate = growth_rate
        
        # Initialize layers with the same structure as original for state_dict compatibility
        layers = []
        for i in range(num_layers):
            layers.append(self._make_layer(num_input_features + i * growth_rate, growth_rate))
        self.layers = nn.ModuleList(layers)
    
    def _make_layer(self, in_features: int, growth_rate: int):
        # Keep the same structure as original
        return nn.Sequential(
            nn.BatchNorm2d(in_features),
            nn.ReLU(inplace=True),  # Keep ReLU but will fuse it in forward
            nn.Conv2d(in_features, growth_rate, kernel_size=3, padding=1, bias=False),
            nn.Dropout(0.0)  # Keep dropout but disable it in forward
        )
    
    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        features = [x]
        
        # Enable TF32 globally for this forward pass
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        for i in range(self.num_layers):
            # Get batchnorm parameters from the original structure
            bn = self.layers[i][0]
            conv = self.layers[i][2]
            
            # Use fused operations where possible
            current_input = torch.cat(features, dim=1)
            
            # BatchNorm + ReLU fusion
            eps = 1e-05
            inv_std = torch.rsqrt(bn.running_var + eps)
            gamma_inv_std = bn.weight * inv_std
            beta_minus_gamma_mean_inv_std = bn.bias - bn.weight * bn.running_mean * inv_std
            
            normalized = current_input * gamma_inv_std.reshape(1, -1, 1, 1) + beta_minus_gamma_mean_inv_std.reshape(1, -1, 1, 1)
            relu_out = normalized.clamp_min(0.0)
            
            # Conv2D - let compiler handle optimization with TF32
            conv_out = torch.conv2d(relu_out, conv.weight, bias=None, stride=1, padding=1, dilation=1)
            
            features.append(conv_out)
        
        # Disable TF32 globally after the forward pass
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return torch.cat(features, dim=1)
