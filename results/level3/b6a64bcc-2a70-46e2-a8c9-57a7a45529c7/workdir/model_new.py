import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        
        # Initialize all weights and biases to match the original model
        self.conv1 = nn.Parameter(torch.empty(64, 3, 3, 3))
        self.bias1 = nn.Parameter(torch.empty(64))
        self.conv2 = nn.Parameter(torch.empty(64, 64, 3, 3)) 
        self.bias2 = nn.Parameter(torch.empty(64))
        self.conv3 = nn.Parameter(torch.empty(128, 64, 3, 3))
        self.bias3 = nn.Parameter(torch.empty(128))
        self.conv4 = nn.Parameter(torch.empty(128, 128, 3, 3))
        self.bias4 = nn.Parameter(torch.empty(128))
        self.conv5 = nn.Parameter(torch.empty(256, 128, 3, 3))
        self.bias5 = nn.Parameter(torch.empty(256))
        self.conv6 = nn.Parameter(torch.empty(256, 256, 3, 3))
        self.bias6 = nn.Parameter(torch.empty(256))
        self.conv7 = nn.Parameter(torch.empty(256, 256, 3, 3))
        self.bias7 = nn.Parameter(torch.empty(256))
        self.conv8 = nn.Parameter(torch.empty(512, 256, 3, 3))
        self.bias8 = nn.Parameter(torch.empty(512))
        self.conv9 = nn.Parameter(torch.empty(512, 512, 3, 3))
        self.bias9 = nn.Parameter(torch.empty(512))
        self.conv10 = nn.Parameter(torch.empty(512, 512, 3, 3))
        self.bias10 = nn.Parameter(torch.empty(512))
        self.conv11 = nn.Parameter(torch.empty(512, 512, 3, 3))
        self.bias11 = nn.Parameter(torch.empty(512))
        self.conv12 = nn.Parameter(torch.empty(512, 512, 3, 3))
        self.bias12 = nn.Parameter(torch.empty(512))
        self.conv13 = nn.Parameter(torch.empty(512, 512, 3, 3))
        self.bias13 = nn.Parameter(torch.empty(512))
        
        # Fully connected layers
        self.fc1 = nn.Parameter(torch.empty(4096, 512 * 7 * 7))
        self.bias_fc1 = nn.Parameter(torch.empty(4096))
        self.fc2 = nn.Parameter(torch.empty(4096, 4096))
        self.bias_fc2 = nn.Parameter(torch.empty(4096))
        self.fc3 = nn.Parameter(torch.empty(num_classes, 4096))
        self.bias_fc3 = nn.Parameter(torch.empty(num_classes))

    def load_state_dict(self, state_dict):
        # Map original state dict keys to new keys
        new_state_dict = {}
        key_mapping = {
            'features.0.weight': 'conv1',
            'features.0.bias': 'bias1',
            'features.2.weight': 'conv2',
            'features.2.bias': 'bias2',
            'features.5.weight': 'conv3',
            'features.5.bias': 'bias3',
            'features.7.weight': 'conv4',
            'features.7.bias': 'bias4',
            'features.10.weight': 'conv5',
            'features.10.bias': 'bias5',
            'features.12.weight': 'conv6',
            'features.12.bias': 'bias6',
            'features.14.weight': 'conv7',
            'features.14.bias': 'bias7',
            'features.17.weight': 'conv8',
            'features.17.bias': 'bias8',
            'features.19.weight': 'conv9',
            'features.19.bias': 'bias9',
            'features.21.weight': 'conv10',
            'features.21.bias': 'bias10',
            'features.24.weight': 'conv11',
            'features.24.bias': 'bias11',
            'features.26.weight': 'conv12',
            'features.26.bias': 'bias12',
            'features.28.weight': 'conv13',
            'features.28.bias': 'bias13',
            'classifier.0.weight': 'fc1',
            'classifier.0.bias': 'bias_fc1',
            'classifier.3.weight': 'fc2',
            'classifier.3.bias': 'bias_fc2',
            'classifier.6.weight': 'fc3',
            'classifier.6.bias': 'bias_fc3'
        }
        
        for old_key, new_key in key_mapping.items():
            if old_key in state_dict:
                new_state_dict[new_key] = state_dict[old_key]
        
        super(ModelNew, self).load_state_dict(new_state_dict)

    def forward(self, x):
        # Enable TF32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Block 1
        x = cuda_extension.conv_forward(x, self.conv1, self.bias1, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.conv_forward(x, self.conv2, self.bias2, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.maxpool_2x2_forward(x)
        
        # Block 2
        x = cuda_extension.conv_forward(x, self.conv3, self.bias3, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.conv_forward(x, self.conv4, self.bias4, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.maxpool_2x2_forward(x)
        
        # Block 3
        x = cuda_extension.conv_forward(x, self.conv5, self.bias5, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.conv_forward(x, self.conv6, self.bias6, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.conv_forward(x, self.conv7, self.bias7, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.maxpool_2x2_forward(x)
        
        # Block 4
        x = cuda_extension.conv_forward(x, self.conv8, self.bias8, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.conv_forward(x, self.conv9, self.bias9, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.conv_forward(x, self.conv10, self.bias10, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.maxpool_2x2_forward(x)
        
        # Block 5
        x = cuda_extension.conv_forward(x, self.conv11, self.bias11, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.conv_forward(x, self.conv12, self.bias12, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.conv_forward(x, self.conv13, self.bias13, [1, 1], [1, 1], [1, 1])
        x = x.clamp_min(0)  # Fused ReLU
        x = cuda_extension.maxpool_2x2_forward(x)
        
        # Flatten
        x = x.flatten(1)
        
        # Fully connected layers with TF32
        x = x.matmul(self.fc1.transpose(0, 1)) + self.bias_fc1
        x = x.clamp_min(0)  # ReLU
        x = x.matmul(self.fc2.transpose(0, 1)) + self.bias_fc2
        x = x.clamp_min(0)  # ReLU
        x = x.matmul(self.fc3.transpose(0, 1)) + self.bias_fc3
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
