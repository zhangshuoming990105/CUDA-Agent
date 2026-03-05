import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, num_classes=1000, input_channels=3, alpha=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.alpha = alpha
        
        # Store all weights as a dictionary to make it easier to map
        self.weights = nn.Module()
        
        # Initial conv
        self.weights.conv1_weight = nn.Parameter(torch.empty(int(32 * alpha), input_channels, 3, 3))
        
        # Batch norm for initial conv
        self.weights.conv1_bn_weight = nn.Parameter(torch.empty(int(32 * alpha)))
        self.weights.conv1_bn_bias = nn.Parameter(torch.empty(int(32 * alpha)))
        self.weights.conv1_bn_running_mean = nn.Parameter(torch.empty(int(32 * alpha)), requires_grad=False)
        self.weights.conv1_bn_running_var = nn.Parameter(torch.empty(int(32 * alpha)), requires_grad=False)
        
        # Depth-wise and point-wise convolutions for each block
        self._initialize_dw_pw_weights()
        
        # Linear layer
        self.weights.fc_weight = nn.Parameter(torch.empty(num_classes, int(1024 * alpha)))
        self.weights.fc_bias = nn.Parameter(torch.empty(num_classes))
        
        # Initialize weights
        self._initialize_weights()
        
        # Compile the model
        self.forward = torch.compile(self.forward, backend='inductor', 
                                    options={'max_autotune': False, 'triton.unique_kernel_names': True})

    def _initialize_dw_pw_weights(self):
        # Create weights for all conv_dw blocks (13 blocks)
        depths = [32, 64, 128, 128, 256, 256, 512, 512, 512, 512, 512, 512, 1024]
        depths = [int(d * self.alpha) for d in depths]
        
        for i in range(1, 14):  # 13 conv_dw blocks
            in_channels = depths[i-1]
            out_channels = depths[i] if i < 13 else 1024
            
            # Depth-wise
            setattr(self.weights, f'dw_conv{i}_weight', nn.Parameter(torch.empty(in_channels, 1, 3, 3)))
            setattr(self.weights, f'dw_conv{i}_bn_weight', nn.Parameter(torch.empty(in_channels)))
            setattr(self.weights, f'dw_conv{i}_bn_bias', nn.Parameter(torch.empty(in_channels)))
            setattr(self.weights, f'dw_conv{i}_bn_running_mean', nn.Parameter(torch.empty(in_channels), requires_grad=False))
            setattr(self.weights, f'dw_conv{i}_bn_running_var', nn.Parameter(torch.empty(in_channels), requires_grad=False))
            
            # Point-wise
            setattr(self.weights, f'pw_conv{i}_weight', nn.Parameter(torch.empty(out_channels, in_channels, 1, 1)))
            setattr(self.weights, f'pw_conv{i}_bn_weight', nn.Parameter(torch.empty(out_channels)))
            setattr(self.weights, f'pw_conv{i}_bn_bias', nn.Parameter(torch.empty(out_channels)))
            setattr(self.weights, f'pw_conv{i}_bn_running_mean', nn.Parameter(torch.empty(out_channels), requires_grad=False))
            setattr(self.weights, f'pw_conv{i}_bn_running_var', nn.Parameter(torch.empty(out_channels), requires_grad=False))

    def _initialize_weights(self):
        # Initialize all weights
        for name, param in self.weights.named_parameters():
            if 'weight' in name and param.dim() == 4 and param.size(2) == 3 and param.size(3) == 3:
                # Depth-wise or regular 3x3 conv
                nn.init.xavier_uniform_(param)
            elif 'weight' in name and param.dim() == 4 and param.size(2) == 1 and param.size(3) == 1:
                # Point-wise conv
                nn.init.xavier_uniform_(param)
            elif 'weight' in name and param.dim() == 2:
                # Linear weight
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
            elif 'running_mean' in name:
                nn.init.zeros_(param)
            elif 'running_var' in name:
                nn.init.ones_(param)

    def load_state_dict(self, state_dict):
        # Custom state dict mapping
        new_state_dict = {}
        
        # Initial conv
        new_state_dict['weights.conv1_weight'] = state_dict['model.0.0.weight']
        
        # Batch norm for initial conv
        new_state_dict['weights.conv1_bn_weight'] = state_dict['model.0.1.weight']
        new_state_dict['weights.conv1_bn_bias'] = state_dict['model.0.1.bias']
        new_state_dict['weights.conv1_bn_running_mean'] = state_dict['model.0.1.running_mean']
        new_state_dict['weights.conv1_bn_running_var'] = state_dict['model.0.1.running_var']
        
        # Conv_dw blocks - these are layers 1 to 13 in model.model
        for i in range(1, 14):
            block_idx = i
            # Depth-wise
            new_state_dict[f'weights.dw_conv{i}_weight'] = state_dict[f'model.{block_idx}.0.weight']
            new_state_dict[f'weights.dw_conv{i}_bn_weight'] = state_dict[f'model.{block_idx}.1.weight']
            new_state_dict[f'weights.dw_conv{i}_bn_bias'] = state_dict[f'model.{block_idx}.1.bias']
            new_state_dict[f'weights.dw_conv{i}_bn_running_mean'] = state_dict[f'model.{block_idx}.1.running_mean']
            new_state_dict[f'weights.dw_conv{i}_bn_running_var'] = state_dict[f'model.{block_idx}.1.running_var']
            
            # Point-wise
            new_state_dict[f'weights.pw_conv{i}_weight'] = state_dict[f'model.{block_idx}.3.weight']
            new_state_dict[f'weights.pw_conv{i}_bn_weight'] = state_dict[f'model.{block_idx}.4.weight']
            new_state_dict[f'weights.pw_conv{i}_bn_bias'] = state_dict[f'model.{block_idx}.4.bias']
            new_state_dict[f'weights.pw_conv{i}_bn_running_mean'] = state_dict[f'model.{block_idx}.4.running_mean']
            new_state_dict[f'weights.pw_conv{i}_bn_running_var'] = state_dict[f'model.{block_idx}.4.running_var']
        
        # Linear layer
        new_state_dict['weights.fc_weight'] = state_dict['fc.weight']
        new_state_dict['weights.fc_bias'] = state_dict['fc.bias']
        
        super().load_state_dict(new_state_dict)

    def forward(self, x):
        # Enable TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Initial conv
        x = torch.conv2d(x, self.weights.conv1_weight, None, [2, 2], [1, 1], [1, 1])
        
        # Batch norm + relu
        inv_std = (self.weights.conv1_bn_running_var + 1e-05).rsqrt()
        gamma_inv_std = self.weights.conv1_bn_weight * inv_std
        beta_minus_mean_inv_std = self.weights.conv1_bn_bias - self.weights.conv1_bn_running_mean * inv_std
        x = x * gamma_inv_std[:, None, None] + beta_minus_mean_inv_std[:, None, None]
        x = x.clamp_min(0.0)
        
        # Conv_dw blocks
        conv_dw_strides = [1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 2]
        
        for i in range(1, 14):
            # Depth-wise conv
            x = torch.conv2d(x, getattr(self.weights, f'dw_conv{i}_weight'), None, 
                            [conv_dw_strides[i-1], conv_dw_strides[i-1]], 
                            [1, 1], [1, 1], getattr(self.weights, f'dw_conv{i}_weight').size(0))
            
            # Batch norm + relu
            dw_inv_std = (getattr(self.weights, f'dw_conv{i}_bn_running_var') + 1e-05).rsqrt()
            dw_gamma_inv_std = getattr(self.weights, f'dw_conv{i}_bn_weight') * dw_inv_std
            dw_beta_minus_mean_inv_std = getattr(self.weights, f'dw_conv{i}_bn_bias') - getattr(self.weights, f'dw_conv{i}_bn_running_mean') * dw_inv_std
            x = x * dw_gamma_inv_std[:, None, None] + dw_beta_minus_mean_inv_std[:, None, None]
            x = x.clamp_min(0.0)
            
            # Point-wise conv
            x = torch.conv2d(x, getattr(self.weights, f'pw_conv{i}_weight'), None, [1, 1], [0, 0], [1, 1])
            
            # Batch norm + relu
            pw_inv_std = (getattr(self.weights, f'pw_conv{i}_bn_running_var') + 1e-05).rsqrt()
            pw_gamma_inv_std = getattr(self.weights, f'pw_conv{i}_bn_weight') * pw_inv_std
            pw_beta_minus_mean_inv_std = getattr(self.weights, f'pw_conv{i}_bn_bias') - getattr(self.weights, f'pw_conv{i}_bn_running_mean') * pw_inv_std
            x = x * pw_gamma_inv_std[:, None, None] + pw_beta_minus_mean_inv_std[:, None, None]
            x = x.clamp_min(0.0)
        
        # AvgPool2d
        x = x.mean(dim=(2, 3), keepdim=True)
        
        # Linear layer
        x = x.reshape(x.size(0), -1)
        x = torch.addmm(self.weights.fc_bias, x, self.weights.fc_weight.t())
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
