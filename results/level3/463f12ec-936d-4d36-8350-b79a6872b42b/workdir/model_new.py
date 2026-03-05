import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj):
        super().__init__()
        # Initialize parameters with the same names as the original model
        self.branch1x1 = nn.Conv2d(in_channels, out_1x1, kernel_size=1)
        
        # Branch3x3 has two Conv2d layers
        self.branch3x3_0 = nn.Conv2d(in_channels, reduce_3x3, kernel_size=1)
        self.branch3x3_1 = nn.Conv2d(reduce_3x3, out_3x3, kernel_size=3, padding=1)
        
        # Branch5x5 has two Conv2d layers
        self.branch5x5_0 = nn.Conv2d(in_channels, reduce_5x5, kernel_size=1)
        self.branch5x5_1 = nn.Conv2d(reduce_5x5, out_5x5, kernel_size=5, padding=2)
        
        # BranchPool has a Conv2d layer at index 1
        self.branch_pool_1 = nn.Conv2d(in_channels, pool_proj, kernel_size=1)

    def load_state_dict(self, state_dict, strict=True):
        # Remap state dict keys from original model to this model
        new_state_dict = {}
        for k, v in state_dict.items():
            if k == 'branch3x3.0.weight':
                new_state_dict['branch3x3_0.weight'] = v
            elif k == 'branch3x3.0.bias':
                new_state_dict['branch3x3_0.bias'] = v
            elif k == 'branch3x3.1.weight':
                new_state_dict['branch3x3_1.weight'] = v
            elif k == 'branch3x3.1.bias':
                new_state_dict['branch3x3_1.bias'] = v
            elif k == 'branch5x5.0.weight':
                new_state_dict['branch5x5_0.weight'] = v
            elif k == 'branch5x5.0.bias':
                new_state_dict['branch5x5_0.bias'] = v
            elif k == 'branch5x5.1.weight':
                new_state_dict['branch5x5_1.weight'] = v
            elif k == 'branch5x5.1.bias':
                new_state_dict['branch5x5_1.bias'] = v
            elif k == 'branch_pool.1.weight':
                new_state_dict['branch_pool_1.weight'] = v
            elif k == 'branch_pool.1.bias':
                new_state_dict['branch_pool_1.bias'] = v
            else:
                new_state_dict[k] = v
        return super().load_state_dict(new_state_dict, strict)

    def state_dict(self, *args, **kwargs):
        # Remap state dict keys from this model to match original model
        state_dict = super().state_dict(*args, **kwargs)
        new_state_dict = {}
        for k, v in state_dict.items():
            if k == 'branch3x3_0.weight':
                new_state_dict['branch3x3.0.weight'] = v
            elif k == 'branch3x3_0.bias':
                new_state_dict['branch3x3.0.bias'] = v
            elif k == 'branch3x3_1.weight':
                new_state_dict['branch3x3.1.weight'] = v
            elif k == 'branch3x3_1.bias':
                new_state_dict['branch3x3.1.bias'] = v
            elif k == 'branch5x5_0.weight':
                new_state_dict['branch5x5.0.weight'] = v
            elif k == 'branch5x5_0.bias':
                new_state_dict['branch5x5.0.bias'] = v
            elif k == 'branch5x5_1.weight':
                new_state_dict['branch5x5.1.weight'] = v
            elif k == 'branch5x5_1.bias':
                new_state_dict['branch5x5.1.bias'] = v
            elif k == 'branch_pool_1.weight':
                new_state_dict['branch_pool.1.weight'] = v
            elif k == 'branch_pool_1.bias':
                new_state_dict['branch_pool.1.bias'] = v
            else:
                new_state_dict[k] = v
        return new_state_dict

    def forward(self, x):
        # Use TF32 for faster convolutions
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Branch 1x1 using PyTorch optimized conv
        branch1x1 = torch.conv2d(x, self.branch1x1.weight, self.branch1x1.bias, stride=[1, 1], padding=[0, 0], dilation=[1, 1])

        # Branch 3x3 using PyTorch optimized conv
        reduce3x3 = torch.conv2d(x, self.branch3x3_0.weight, self.branch3x3_0.bias, stride=[1, 1], padding=[0, 0], dilation=[1, 1])
        branch3x3 = torch.conv2d(reduce3x3, self.branch3x3_1.weight, self.branch3x3_1.bias, stride=[1, 1], padding=[1, 1], dilation=[1, 1])

        # Branch 5x5 using PyTorch optimized conv
        reduce5x5 = torch.conv2d(x, self.branch5x5_0.weight, self.branch5x5_0.bias, stride=[1, 1], padding=[0, 0], dilation=[1, 1])
        branch5x5 = torch.conv2d(reduce5x5, self.branch5x5_1.weight, self.branch5x5_1.bias, stride=[1, 1], padding=[2, 2], dilation=[1, 1])

        # Branch max pooling + conv using PyTorch optimized operations
        branch_pool = torch.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        branch_pool = torch.conv2d(branch_pool, self.branch_pool_1.weight, self.branch_pool_1.bias, stride=[1, 1], padding=[0, 0], dilation=[1, 1])

        # Concatenate all branches
        outputs = [branch1x1, branch3x3, branch5x5, branch_pool]
        result = torch.cat(outputs, 1)
        
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return result

# Apply torch compile to the model
ModelNew = torch.compile(ModelNew)
