import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        batch_size, num_heads, seq_len, d_k = Q.shape
        
        # Use TF32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Step 1: Compute Q @ K.transpose(-2, -1)
        qk = Q @ K.transpose(-1, -2)
        
        # Step 2: Divide by sqrt(d_k) and compute softmax
        qk = qk / (d_k ** 0.5)
        softmax_qk = qk.softmax(dim=-1)
        
        # Step 3: Compute output = softmax_qk @ V
        output = softmax_qk @ V
        
        # Disable TF32 for other operations
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        return output
