import torch
import torch.nn as nn
import cuda_extension

class DenseBlock(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        super(DenseBlock, self).__init__()
        layers = []
        for i in range(num_layers):
            in_features = num_input_features + i * growth_rate
            layers.append(nn.Sequential(
                nn.BatchNorm2d(in_features),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_features, growth_rate, kernel_size=3, padding=1, bias=False),
                nn.Dropout(0.0),
            ))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            # Use fused batchnorm+relu
            x_relu = cuda_extension.fused_batchnorm_relu_forward(
                x,
                layer[0].weight,
                layer[0].bias,
                layer[0].running_mean,
                layer[0].running_var,
                layer[0].eps
            )
            # cuDNN convolution
            new_feature = cuda_extension.conv_forward(
                x_relu, 
                layer[2].weight, 
                None, 
                stride=[1, 1], 
                padding=[1, 1], 
                dilation=[1, 1]
            )
            features.append(new_feature)
            x = torch.cat(features, 1)
        return x

class TransitionLayer(nn.Module):
    def __init__(self, num_input_features: int, num_output_features: int):
        super(TransitionLayer, self).__init__()
        self.transition = nn.Sequential(
            nn.BatchNorm2d(num_input_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_input_features, num_output_features, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        # Use fused batchnorm+relu
        x_relu = cuda_extension.fused_batchnorm_relu_forward(
            x,
            self.transition[0].weight,
            self.transition[0].bias,
            self.transition[0].running_mean,
            self.transition[0].running_var,
            self.transition[0].eps
        )
        # cuDNN convolution
        x_conv = cuda_extension.conv_forward(
            x_relu, 
            self.transition[2].weight, 
            None, 
            stride=[1, 1], 
            padding=[0, 0], 
            dilation=[1, 1]
        )
        # AvgPool2d using view and mean
        n, c, h, w = x_conv.size()
        x_pool = x_conv.view(n, c, h // 2, 2, w // 2, 2).mean(dim=(3, 5))
        return x_pool

class ModelNew(nn.Module):
    def __init__(self, growth_rate: int = 32, num_classes: int = 10):
        super(ModelNew, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        num_features = 64
        block_layers = [6, 12, 24, 16]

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

        self.final_bn = nn.BatchNorm2d(num_features)
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Enable TF32 for better performance
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True

        # Set cuDNN to use TF32
        torch.backends.cudnn.benchmark = True

        # Initial convolution using cuDNN
        x = cuda_extension.conv_forward(
            x, 
            self.features[0].weight, 
            None, 
            stride=[2, 2], 
            padding=[3, 3], 
            dilation=[1, 1]
        )

        # Use fused batchnorm+relu
        x_relu = cuda_extension.fused_batchnorm_relu_forward(
            x,
            self.features[1].weight,
            self.features[1].bias,
            self.features[1].running_mean,
            self.features[1].running_var,
            self.features[1].eps
        )

        # MaxPool2d using view and max
        n, c, h, w = x_relu.size()
        x_pool = x_relu.view(n, c, h // 2, 2, w // 2, 2).max(dim=3)[0].max(dim=4)[0]

        for i, block in enumerate(self.dense_blocks):
            x = block(x_pool if i == 0 else x)
            if i != len(self.dense_blocks) - 1:
                x = self.transition_layers[i](x)

        # Use fused batchnorm+relu for final bn
        x_relu = cuda_extension.fused_batchnorm_relu_forward(
            x,
            self.final_bn.weight,
            self.final_bn.bias,
            self.final_bn.running_mean,
            self.final_bn.running_var,
            self.final_bn.eps
        )

        # AdaptiveAvgPool2d
        x_avg = x_relu.mean(dim=(2, 3))

        # Linear classifier - use TF32
        x = torch.matmul(x_avg, self.classifier.weight.T) + self.classifier.bias

        # Disable TF32 and cuDNN benchmark
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

        return x
