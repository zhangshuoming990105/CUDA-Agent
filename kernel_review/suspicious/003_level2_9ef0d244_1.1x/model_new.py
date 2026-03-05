import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that performs matrix multiplication with cuBLAS and fuses
    batch normalization, bias addition, division, and Swish activation into a single kernel.
    """
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super(ModelNew, self).__init__()
        # Preserve original structure for state_dict compatibility
        self.matmul = nn.Linear(in_features, out_features)  # We'll use the weights/bias but not the forward pass
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)  # Preserve BN params/stats
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.divide_value = divide_value
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        # Step 1: Matrix multiplication using cuBLAS with TF32 for better performance
        weight = self.matmul.weight
        
        # Enable TF32 for this operation
        # torch.backends.cuda.matmul.allow_tf32 = True
        x = x @ weight.T
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Step 2: Use custom fused kernel for all postprocessing steps
        x = cuda_extension.fused_postprocess_forward(
            x,
            self.matmul.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.weight,
            self.bn.bias,
            self.bias,
            self.divide_value,
            self.bn.eps
        )
        return x
