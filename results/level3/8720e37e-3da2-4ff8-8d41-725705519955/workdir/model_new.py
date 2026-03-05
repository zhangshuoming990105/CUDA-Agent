import torch
import torch.nn as nn

# Enable TF32 for better performance
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        """
        LeNet-5 architecture implementation in PyTorch.

        :param num_classes: The number of output classes.
        """
        super().__init__()

        # Initialize parameters to match the original model
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)
        self.fc1 = nn.Linear(in_features=16*5*5, out_features=120)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        self.fc3 = nn.Linear(in_features=84, out_features=num_classes)

    @torch.compile(backend='inductor', options={'max_autotune': True})
    def forward(self, x):
        # First convolution
        x = torch.conv2d(x, self.conv1.weight, self.conv1.bias, stride=1, padding=0)
        
        # ReLU
        x = x.clamp_min(0)
        
        # Max pooling
        x = torch.max_pool2d(x, kernel_size=2, stride=2)
        
        # Second convolution
        x = torch.conv2d(x, self.conv2.weight, self.conv2.bias, stride=1, padding=0)
        
        # ReLU
        x = x.clamp_min(0)
        
        # Max pooling
        x = torch.max_pool2d(x, kernel_size=2, stride=2)
        
        # Flatten
        x = x.reshape(-1, 16*5*5)
        
        # Fully connected layers using addmm for better performance
        x = torch.addmm(self.fc1.bias, x, self.fc1.weight.transpose(0, 1))
        x = x.clamp_min(0)
        x = torch.addmm(self.fc2.bias, x, self.fc2.weight.transpose(0, 1))
        x = x.clamp_min(0)
        x = torch.addmm(self.fc3.bias, x, self.fc3.weight.transpose(0, 1))
        
        return x
