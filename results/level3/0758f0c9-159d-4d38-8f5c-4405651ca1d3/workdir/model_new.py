import torch
import torch.nn as nn
import cuda_extension

class DenseBlock(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        super(DenseBlock, self).__init__()
        
        layers = []
        for i in range(num_layers):
            in_features = num_input_features + i * growth_rate
            
            # Create the same structure as original (BatchNorm2D -> ReLU -> Conv2D -> Dropout)
            # We'll keep Dropout as an empty module since it does nothing in inference mode
            layer = nn.ModuleList([
                nn.BatchNorm2d(in_features),
                nn.ReLU(inplace=True),  # Keep as empty module
                nn.Conv2d(in_features, growth_rate, kernel_size=3, padding=1, bias=False),
                nn.Dropout(0.0)         # Keep as empty module
            ])
            layers.append(layer)
        
        self.layers = nn.ModuleList(layers)
        self.bn_eps = 1e-05

    def forward(self, x):
        for layer in self.layers:
            # Get batch norm parameters
            bn = layer[0]
            
            # BatchNorm2D - apply to current x (concatenated features)
            x_normalized = (x - bn.running_mean.view(1, -1, 1, 1)) * \
                          torch.rsqrt(bn.running_var.view(1, -1, 1, 1) + self.bn_eps) * \
                          bn.weight.view(1, -1, 1, 1) + bn.bias.view(1, -1, 1, 1)
            
            # ReLU
            x_relu = x_normalized.clamp_min(0)
            
            # Conv2D using cuDNN
            conv_weight = layer[2].weight
            stride = [1, 1]
            padding = [1, 1]
            dilation = [1, 1]
            
            new_feature = cuda_extension.conv_forward(x_relu, conv_weight, None, stride, padding, dilation)
            
            # Use fused kernel for concatenation
            x = cuda_extension.dense_block_fusion_forward(x, new_feature)
            
        return x

class TransitionLayer(nn.Module):
    def __init__(self, num_input_features: int, num_output_features: int):
        super(TransitionLayer, self).__init__()
        
        # Create the same structure as original
        self.transition = nn.ModuleList([
            nn.BatchNorm2d(num_input_features),
            nn.ReLU(inplace=True),  # Keep as empty module
            nn.Conv2d(num_input_features, num_output_features, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2)  # Keep as empty module
        ])
        
        self.bn_eps = 1e-05

    def forward(self, x):
        # Get batch norm parameters
        bn = self.transition[0]
        
        # BatchNorm2D
        x_normalized = (x - bn.running_mean.view(1, -1, 1, 1)) * \
                      torch.rsqrt(bn.running_var.view(1, -1, 1, 1) + self.bn_eps) * \
                      bn.weight.view(1, -1, 1, 1) + bn.bias.view(1, -1, 1, 1)
        
        # ReLU
        x_relu = x_normalized.clamp_min(0)
        
        # Conv2D using cuDNN (1x1)
        conv_weight = self.transition[2].weight
        stride = [1, 1]
        padding = [0, 0]
        dilation = [1, 1]
        x_conv = cuda_extension.conv_forward(x_relu, conv_weight, None, stride, padding, dilation)
        
        # AvgPool2D 2x2 stride 2 using custom kernel
        x_pool = cuda_extension.transition_avg_pool_forward(x_conv)
        
        return x_pool

class ModelNew(nn.Module):
    def __init__(self, growth_rate: int = 32, num_classes: int = 1000):
        super(ModelNew, self).__init__()
        
        # Initial features - same structure as original
        self.features = nn.ModuleList([
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),  # Keep as empty module
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)  # Keep as empty module
        ])

        # Dense blocks and transition layers
        num_features = 64
        block_layers = [6, 12, 48, 32]
        
        self.dense_blocks = nn.ModuleList()
        self.transition_layers = nn.ModuleList()
        
        for i, num_layers in enumerate(block_layers):
            block = DenseBlock(num_layers=num_layers, num_input_features=num_features, growth_rate=growth_rate)
            self.dense_blocks.append(block)
            num_features = num_features + num_layers * growth_rate
            
            if i != len(block_layers) - 1:
                transition = TransitionLayer(num_input_features=num_features, num_output_features=num_features // 2)
                self.transition_layers.append(transition)
                num_features = num_features // 2
        
        # Final batch norm and classifier
        self.final_bn = nn.BatchNorm2d(num_features)
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Enable TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.enabled = True
        
        # Initial convolution using cuDNN
        stride = [2, 2]
        padding = [3, 3]
        dilation = [1, 1]
        x = cuda_extension.conv_forward(x, self.features[0].weight, None, stride, padding, dilation)
        
        # Initial batch norm + relu
        bn = self.features[1]
        x_normalized = (x - bn.running_mean.view(1, -1, 1, 1)) * \
                      torch.rsqrt(bn.running_var.view(1, -1, 1, 1) + 1e-05) * \
                      bn.weight.view(1, -1, 1, 1) + bn.bias.view(1, -1, 1, 1)
        x = x_normalized.clamp_min(0)
        
        # MaxPool 3x3 stride 2 padding 1
        x = torch.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        
        # Dense blocks and transitions
        for i, block in enumerate(self.dense_blocks):
            x = block(x)
            if i != len(self.dense_blocks) - 1:
                x = self.transition_layers[i](x)
        
        # Final batch norm + relu
        x_normalized = (x - self.final_bn.running_mean.view(1, -1, 1, 1)) * \
                      torch.rsqrt(self.final_bn.running_var.view(1, -1, 1, 1) + 1e-05) * \
                      self.final_bn.weight.view(1, -1, 1, 1) + self.final_bn.bias.view(1, -1, 1, 1)
        x = x_normalized.clamp_min(0)
        
        # Adaptive avg pool to 1x1
        x = torch.mean(x, dim=(2, 3))
        
        # Linear classifier
        x = torch.matmul(x, self.classifier.weight.t()) + self.classifier.bias
        
        # Disable TensorFloat32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
