import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, embed_dim, num_heads):
        """
        Optimized Attention Block using custom CUDA operations.
        :param embed_dim: Embedding dimension (the number of channels)
        :param num_heads: Number of attention heads
        """
        super().__init__()
        # Initialize parameters with names matching the original model
        self.attn = nn.Module()
        self.attn.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.attn.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        self.attn.out_proj = nn.Module()
        self.attn.out_proj.weight = nn.Parameter(torch.empty(embed_dim, embed_dim))
        self.attn.out_proj.bias = nn.Parameter(torch.empty(embed_dim))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.empty(embed_dim))
        self.norm.bias = nn.Parameter(torch.empty(embed_dim))
        self.num_heads = num_heads
        self.embed_dim = embed_dim

    def forward(self, x):
        """
        Forward pass of the optimized AttentionBlock.
        :param x: Input tensor of shape (B, C, H, W)
        :return: Output tensor of the same shape (B, C, H, W)
        """
        B, C, H, W = x.shape
        seq_len = H * W
        
        # Reshape input to (seq_len, batch_size, embed_dim)
        x_reshaped = x.view(B, C, seq_len).permute(2, 0, 1)
        
        # Enable TF32 for faster matrix operations
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # 1. Compute q, k, v using in_proj
        qkv = x_reshaped @ self.attn.in_proj_weight.t() + self.attn.in_proj_bias
        q, k, v = qkv.chunk(3, dim=-1)
        
        # 2. Reshape for multi-head attention
        head_dim = self.embed_dim // self.num_heads
        
        q = q.reshape(seq_len, B, self.num_heads, head_dim).permute(1, 2, 0, 3)  # (B, num_heads, seq_len, head_dim)
        k = k.reshape(seq_len, B, self.num_heads, head_dim).permute(1, 2, 0, 3)  # (B, num_heads, seq_len, head_dim)
        v = v.reshape(seq_len, B, self.num_heads, head_dim).permute(1, 2, 0, 3)  # (B, num_heads, seq_len, head_dim)
        
        # 3. Compute attention weights with TF32
        attn_weights = q @ k.transpose(-1, -2) / (head_dim ** 0.5)
        attn_weights = attn_weights.softmax(dim=-1)
        
        # 4. Compute output
        out = attn_weights @ v
        out = out.permute(2, 0, 1, 3).reshape(seq_len, B, self.embed_dim)
        
        # 5. Output projection
        out = out @ self.attn.out_proj.weight.t() + self.attn.out_proj.bias
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        # 6. Residual connection
        out = out + x_reshaped
        
        # 7. Fused Layer norm using custom kernel
        out = out.reshape(seq_len * B, self.embed_dim)
        out = cuda_extension.fused_layer_norm_forward(out, self.norm.weight, self.norm.bias)
        out = out.reshape(seq_len, B, self.embed_dim)
        
        # Reshape back to original shape
        out = out.permute(1, 2, 0).view(B, C, H, W)
        
        return out
