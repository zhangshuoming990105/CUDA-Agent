import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.num_classes = num_classes
        
        # Create features sequential
        self.features = nn.Sequential()
        
        # First layer: Conv2d
        self.features.append(nn.Conv2d(3, 32, 3, 2, 1, bias=False))
        # Second layer: BatchNorm2d
        self.features.append(nn.BatchNorm2d(32))
        # Third layer: ReLU6
        self.features.append(nn.ReLU6(inplace=True))
        
        # Inverted residual blocks
        inverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        
        input_channel = 32
        
        for t, c, n, s in inverted_residual_setting:
            output_channel = c
            for i in range(n):
                stride = s if i == 0 else 1
                
                # Create sequential for each inverted residual block
                block = nn.Sequential()
                
                if t != 1:
                    # Pointwise convolution
                    block.append(nn.Conv2d(input_channel, int(input_channel * t), 1, 1, 0, bias=False))
                    block.append(nn.BatchNorm2d(int(input_channel * t)))
                    block.append(nn.ReLU6(inplace=True))
                
                # Depthwise convolution
                block.append(nn.Conv2d(int(input_channel * t), int(input_channel * t), 3, stride, 1, groups=int(input_channel * t), bias=False))
                block.append(nn.BatchNorm2d(int(input_channel * t)))
                block.append(nn.ReLU6(inplace=True))
                
                # Pointwise linear convolution
                block.append(nn.Conv2d(int(input_channel * t), output_channel, 1, 1, 0, bias=False))
                block.append(nn.BatchNorm2d(output_channel))
                
                self.features.append(block)
                input_channel = output_channel
        
        # Last convolution
        self.features.append(nn.Conv2d(input_channel, 1280, 1, 1, 0, bias=False))
        # BatchNorm
        self.features.append(nn.BatchNorm2d(1280))
        # ReLU6
        self.features.append(nn.ReLU6(inplace=True))
        # AdaptiveAvgPool2d
        self.features.append(nn.AdaptiveAvgPool2d((1, 1)))
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.0),
            nn.Linear(1280, num_classes),
        )
    
    def _batch_norm_inference(self, x, bn_module, eps=1e-05):
        running_mean = bn_module.running_mean
        running_var = bn_module.running_var
        weight = bn_module.weight
        bias = bn_module.bias
        
        inv_std = torch.rsqrt(running_var + eps)
        scale = weight * inv_std
        shift = bias - running_mean * scale
        
        return x * scale[None, :, None, None] + shift[None, :, None, None]
    
    @torch.compile
    def forward(self, x):
        # Enable TensorFloat32
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # First convolution
        x = torch.conv2d(x, self.features[0].weight, None, stride=2, padding=1, dilation=1, groups=1)
        
        # First batch norm and relu6
        x = self._batch_norm_inference(x, self.features[1])
        x = x.clamp(0, 6)
        
        # Inverted residual blocks - start from index 3
        idx = 3
        input_channel = 32
        
        inverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        
        for t, c, n, s in inverted_residual_setting:
            output_channel = c
            for i in range(n):
                stride = s if i == 0 else 1
                block = self.features[idx]
                hidden_dim = int(input_channel * t)
                
                if t != 1:
                    # Pointwise convolution
                    x_pw = torch.conv2d(x, block[0].weight, None, stride=1, padding=0, dilation=1, groups=1)
                    x_pw = self._batch_norm_inference(x_pw, block[1])
                    x_pw = x_pw.clamp(0, 6)
                else:
                    x_pw = x
                
                # Depthwise convolution
                dw_idx = 0 if t == 1 else 3
                x_dw = torch.conv2d(x_pw, block[dw_idx].weight, None, stride=stride, padding=1, dilation=1, groups=hidden_dim)
                x_dw = self._batch_norm_inference(x_dw, block[dw_idx + 1])
                x_dw = x_dw.clamp(0, 6)
                
                # Pointwise linear convolution
                pwl_idx = 3 if t == 1 else 6
                x_pwl = torch.conv2d(x_dw, block[pwl_idx].weight, None, stride=1, padding=0, dilation=1, groups=1)
                x_pwl = self._batch_norm_inference(x_pwl, block[pwl_idx + 1])
                
                # Residual connection if applicable
                if stride == 1 and input_channel == output_channel:
                    x = x + x_pwl
                else:
                    x = x_pwl
                
                input_channel = output_channel
                idx += 1
        
        # Last convolution
        x = torch.conv2d(x, self.features[idx].weight, None, stride=1, padding=0, dilation=1, groups=1)
        
        # Last batch norm and relu6
        x = self._batch_norm_inference(x, self.features[idx + 1])
        x = x.clamp(0, 6)
        
        # Adaptive average pooling
        x = x.mean(dim=(2, 3), keepdim=True)
        
        # Linear layer
        x = x.view(x.size(0), -1)
        x = torch.matmul(x, self.classifier[1].weight.t()) + self.classifier[1].bias
        
        # Disable TensorFloat32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x