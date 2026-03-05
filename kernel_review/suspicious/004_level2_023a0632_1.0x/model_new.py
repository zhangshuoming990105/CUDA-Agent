import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    """
    Optimized model that uses cuBLAS for GEMM with TF32 and a fused kernel for BatchNorm + GELU + ReLU.
    """
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        # Initialize parameters to match the original model's state_dict structure
        self.gemm = nn.Module()
        self.gemm.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.gemm.bias = nn.Parameter(torch.zeros(out_features))
        
        self.batch_norm = nn.Module()
        self.batch_norm.weight = nn.Parameter(torch.ones(out_features))
        self.batch_norm.bias = nn.Parameter(torch.zeros(out_features))
        self.batch_norm.running_mean = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        self.batch_norm.running_var = nn.Parameter(torch.ones(out_features), requires_grad=False)
        self.batch_norm.num_batches_tracked = nn.Parameter(torch.tensor(0), requires_grad=False)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        # Enable TF32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        # Use PyTorch's optimized addmm (fuses matmul and addition)
        x = torch.addmm(self.gemm.bias, x, self.gemm.weight.t())
        # Disable TF32 for subsequent operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # Use fused kernel for BatchNorm + GELU + ReLU
        x = cuda_extension.fused_batchnorm_gelu_relu_forward(
            x, self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var
        )
        return x
