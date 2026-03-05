import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, input_channels, stages, block_widths, output_classes):
        super(ModelNew, self).__init__()

        self.stages = stages
        self.block_widths = block_widths

        # Initialize feature_extractor with dummy layers to preserve state_dict structure
        self.feature_extractor = nn.ModuleList()
        
        # Stage 1
        self.feature_extractor.append(nn.ModuleList([
            nn.Conv2d(input_channels, block_widths[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(block_widths[0]),
            nn.ReLU(),  # Dummy, not used in forward
            nn.Conv2d(block_widths[0], block_widths[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(block_widths[0]),
            nn.ReLU(),  # Dummy, not used in forward
            nn.MaxPool2d(kernel_size=2, stride=2)  # Dummy, not used in forward
        ]))

        # Stage 2
        self.feature_extractor.append(nn.ModuleList([
            nn.Conv2d(block_widths[0], block_widths[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(block_widths[1]),
            nn.ReLU(),  # Dummy
            nn.Conv2d(block_widths[1], block_widths[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(block_widths[1]),
            nn.ReLU(),  # Dummy
            nn.MaxPool2d(kernel_size=2, stride=2)  # Dummy
        ]))

        # Stage 3
        self.feature_extractor.append(nn.ModuleList([
            nn.Conv2d(block_widths[1], block_widths[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(block_widths[2]),
            nn.ReLU(),  # Dummy
            nn.Conv2d(block_widths[2], block_widths[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(block_widths[2]),
            nn.ReLU(),  # Dummy
            nn.MaxPool2d(kernel_size=2, stride=2)  # Dummy
        ]))

        # Final fully connected layer for classification
        self.fc = nn.Linear(block_widths[-1], output_classes)

    def forward(self, x):
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True

        # Stage 1
        x = cuda_extension.conv_forward(x, self.feature_extractor[0][0].weight, self.feature_extractor[0][0].bias,
                                        [1, 1], [1, 1], [1, 1])
        x = cuda_extension.fused_batchnorm_relu_forward(x, self.feature_extractor[0][1].weight, self.feature_extractor[0][1].bias,
                                                       self.feature_extractor[0][1].running_mean, self.feature_extractor[0][1].running_var,
                                                       self.feature_extractor[0][1].eps)
        x = cuda_extension.conv_forward(x, self.feature_extractor[0][3].weight, self.feature_extractor[0][3].bias,
                                        [1, 1], [1, 1], [1, 1])
        x = cuda_extension.fused_batchnorm_relu_maxpool_forward(x, self.feature_extractor[0][4].weight, self.feature_extractor[0][4].bias,
                                                               self.feature_extractor[0][4].running_mean, self.feature_extractor[0][4].running_var,
                                                               self.feature_extractor[0][4].eps)

        # Stage 2
        x = cuda_extension.conv_forward(x, self.feature_extractor[1][0].weight, self.feature_extractor[1][0].bias,
                                        [1, 1], [1, 1], [1, 1])
        x = cuda_extension.fused_batchnorm_relu_forward(x, self.feature_extractor[1][1].weight, self.feature_extractor[1][1].bias,
                                                       self.feature_extractor[1][1].running_mean, self.feature_extractor[1][1].running_var,
                                                       self.feature_extractor[1][1].eps)
        x = cuda_extension.conv_forward(x, self.feature_extractor[1][3].weight, self.feature_extractor[1][3].bias,
                                        [1, 1], [1, 1], [1, 1])
        x = cuda_extension.fused_batchnorm_relu_maxpool_forward(x, self.feature_extractor[1][4].weight, self.feature_extractor[1][4].bias,
                                                               self.feature_extractor[1][4].running_mean, self.feature_extractor[1][4].running_var,
                                                               self.feature_extractor[1][4].eps)

        # Stage 3
        x = cuda_extension.conv_forward(x, self.feature_extractor[2][0].weight, self.feature_extractor[2][0].bias,
                                        [1, 1], [1, 1], [1, 1])
        x = cuda_extension.fused_batchnorm_relu_forward(x, self.feature_extractor[2][1].weight, self.feature_extractor[2][1].bias,
                                                       self.feature_extractor[2][1].running_mean, self.feature_extractor[2][1].running_var,
                                                       self.feature_extractor[2][1].eps)
        x = cuda_extension.conv_forward(x, self.feature_extractor[2][3].weight, self.feature_extractor[2][3].bias,
                                        [1, 1], [1, 1], [1, 1])
        x = cuda_extension.fused_batchnorm_relu_maxpool_forward(x, self.feature_extractor[2][4].weight, self.feature_extractor[2][4].bias,
                                                               self.feature_extractor[2][4].running_mean, self.feature_extractor[2][4].running_var,
                                                               self.feature_extractor[2][4].eps)

        # Global Average Pooling
        x = cuda_extension.global_avg_pool_parallel_forward(x)

        # Fully Connected
        x = x @ self.fc.weight.T + self.fc.bias

        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False

        return x
