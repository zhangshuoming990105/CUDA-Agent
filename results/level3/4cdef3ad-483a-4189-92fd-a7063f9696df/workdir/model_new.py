import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.num_classes = num_classes
        
        # Initialize parameters matching original model's state dict
        # Block 1
        self.features_0_weight = nn.Parameter(torch.randn(64, 3, 3, 3))
        self.features_0_bias = nn.Parameter(torch.zeros(64))
        self.features_2_weight = nn.Parameter(torch.randn(64, 64, 3, 3))
        self.features_2_bias = nn.Parameter(torch.zeros(64))
        
        # Block 2
        self.features_5_weight = nn.Parameter(torch.randn(128, 64, 3, 3))
        self.features_5_bias = nn.Parameter(torch.zeros(128))
        self.features_7_weight = nn.Parameter(torch.randn(128, 128, 3, 3))
        self.features_7_bias = nn.Parameter(torch.zeros(128))
        
        # Block 3
        self.features_10_weight = nn.Parameter(torch.randn(256, 128, 3, 3))
        self.features_10_bias = nn.Parameter(torch.zeros(256))
        self.features_12_weight = nn.Parameter(torch.randn(256, 256, 3, 3))
        self.features_12_bias = nn.Parameter(torch.zeros(256))
        self.features_14_weight = nn.Parameter(torch.randn(256, 256, 3, 3))
        self.features_14_bias = nn.Parameter(torch.zeros(256))
        self.features_16_weight = nn.Parameter(torch.randn(256, 256, 3, 3))
        self.features_16_bias = nn.Parameter(torch.zeros(256))
        
        # Block 4
        self.features_19_weight = nn.Parameter(torch.randn(512, 256, 3, 3))
        self.features_19_bias = nn.Parameter(torch.zeros(512))
        self.features_21_weight = nn.Parameter(torch.randn(512, 512, 3, 3))
        self.features_21_bias = nn.Parameter(torch.zeros(512))
        self.features_23_weight = nn.Parameter(torch.randn(512, 512, 3, 3))
        self.features_23_bias = nn.Parameter(torch.zeros(512))
        self.features_25_weight = nn.Parameter(torch.randn(512, 512, 3, 3))
        self.features_25_bias = nn.Parameter(torch.zeros(512))
        
        # Block 5
        self.features_28_weight = nn.Parameter(torch.randn(512, 512, 3, 3))
        self.features_28_bias = nn.Parameter(torch.zeros(512))
        self.features_30_weight = nn.Parameter(torch.randn(512, 512, 3, 3))
        self.features_30_bias = nn.Parameter(torch.zeros(512))
        self.features_32_weight = nn.Parameter(torch.randn(512, 512, 3, 3))
        self.features_32_bias = nn.Parameter(torch.zeros(512))
        self.features_34_weight = nn.Parameter(torch.randn(512, 512, 3, 3))
        self.features_34_bias = nn.Parameter(torch.zeros(512))
        
        # Classifier
        self.classifier_0_weight = nn.Parameter(torch.randn(4096, 512 * 7 * 7))
        self.classifier_0_bias = nn.Parameter(torch.zeros(4096))
        self.classifier_3_weight = nn.Parameter(torch.randn(4096, 4096))
        self.classifier_3_bias = nn.Parameter(torch.zeros(4096))
        self.classifier_6_weight = nn.Parameter(torch.randn(1000, 4096))
        self.classifier_6_bias = nn.Parameter(torch.zeros(1000))
    
    def load_state_dict(self, state_dict):
        # Custom state dict loading to map original keys to new ones
        new_state_dict = {}
        
        for old_key, param in state_dict.items():
            if old_key.startswith('features.'):
                # Replace 'features.0.weight' with 'features_0_weight'
                new_key = old_key.replace('.', '_')
            elif old_key.startswith('classifier.'):
                # Replace 'classifier.0.weight' with 'classifier_0_weight'
                new_key = old_key.replace('.', '_')
            else:
                new_key = old_key
            new_state_dict[new_key] = param
        
        super().load_state_dict(new_state_dict)
    
    @torch.compile
    def forward(self, x):
        # Enable TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Block 1
        x = cuda_extension.conv_forward(x, self.features_0_weight, self.features_0_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = cuda_extension.conv_forward(x, self.features_2_weight, self.features_2_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = torch.max_pool2d(x, kernel_size=2, stride=2)
        
        # Block 2
        x = cuda_extension.conv_forward(x, self.features_5_weight, self.features_5_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = cuda_extension.conv_forward(x, self.features_7_weight, self.features_7_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = torch.max_pool2d(x, kernel_size=2, stride=2)
        
        # Block 3
        x = cuda_extension.conv_forward(x, self.features_10_weight, self.features_10_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = cuda_extension.conv_forward(x, self.features_12_weight, self.features_12_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = cuda_extension.conv_forward(x, self.features_14_weight, self.features_14_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = cuda_extension.conv_forward(x, self.features_16_weight, self.features_16_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = torch.max_pool2d(x, kernel_size=2, stride=2)
        
        # Block 4
        x = cuda_extension.conv_forward(x, self.features_19_weight, self.features_19_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = cuda_extension.conv_forward(x, self.features_21_weight, self.features_21_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = cuda_extension.conv_forward(x, self.features_23_weight, self.features_23_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = cuda_extension.conv_forward(x, self.features_25_weight, self.features_25_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = torch.max_pool2d(x, kernel_size=2, stride=2)
        
        # Block 5
        x = cuda_extension.conv_forward(x, self.features_28_weight, self.features_28_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = cuda_extension.conv_forward(x, self.features_30_weight, self.features_30_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = cuda_extension.conv_forward(x, self.features_32_weight, self.features_32_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = cuda_extension.conv_forward(x, self.features_34_weight, self.features_34_bias, [1, 1], [1, 1], [1, 1])
        x = torch.relu(x)
        x = torch.max_pool2d(x, kernel_size=2, stride=2)
        
        # Classifier - use TF32 for faster matmuls
        x = torch.flatten(x, 1)
        x = torch.addmm(self.classifier_0_bias, x, self.classifier_0_weight.t())
        x = torch.relu(x)
        x = torch.addmm(self.classifier_3_bias, x, self.classifier_3_weight.t())
        x = torch.relu(x)
        x = torch.addmm(self.classifier_6_bias, x, self.classifier_6_weight.t())
        
        # Disable TensorFloat32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
