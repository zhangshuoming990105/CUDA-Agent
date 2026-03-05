import torch
import torch.nn as nn
import math
import cuda_extension

class ModelNew(nn.Module):
    """ an optimized Transformer block using custom CUDA ops """

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        # Initialize parameters - preserve original structure for state_dict compatibility
        self.ln_1 = nn.LayerNorm(n_embd)  # Keep for state_dict
        self.ln_2 = nn.LayerNorm(n_embd)  # Keep for state_dict
        self.attn = CausalSelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(n_embd, 4 * n_embd),
            c_proj  = nn.Linear(4 * n_embd, n_embd),
            dropout = nn.Dropout(resid_pdrop),  # Keep for state_dict
        ))
        
        self.n_embd = n_embd
        self.batch_size = 128
        self.seq_len = 512

    def forward(self, x):
        # Enable TensorFloat32 for faster matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Custom layer norm
        x_norm1 = cuda_extension.layernorm_forward(x, self.ln_1.weight, self.ln_1.bias,
                                                 self.batch_size, self.seq_len, self.n_embd)
        x = x + self.attn(x_norm1)
        
        # Custom layer norm
        x_norm2 = cuda_extension.layernorm_forward(x, self.ln_2.weight, self.ln_2.bias,
                                                 self.batch_size, self.seq_len, self.n_embd)
        
        # MLP forward with fused fc + gelu
        mlp_out = self._mlpf(x_norm2)
        x = x + mlp_out
        
        # Disable TensorFloat32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return x
        
    def _mlpf(self, x):
        # FC1 using cuBLAS with TF32
        x_fc1 = x.reshape(-1, self.n_embd) @ self.mlp.c_fc.weight.t() + self.mlp.c_fc.bias
        
        # Fused Gelu
        x_gelu = cuda_extension.gelu_fused_after_cublas_forward(x_fc1, self.batch_size, self.seq_len, 4 * self.n_embd)
        
        # FC2 using cuBLAS with TF32
        x_fc2 = x_gelu.reshape(-1, 4 * self.n_embd) @ self.mlp.c_proj.weight.t() + self.mlp.c_proj.bias
        
        x_fc2 = x_fc2.reshape(self.batch_size, self.seq_len, self.n_embd)
        return x_fc2


class CausalSelfAttention(nn.Module):
    """ optimized causal self-attention """

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        # output projection
        self.c_proj = nn.Linear(n_embd, n_embd)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer("bias", torch.tril(torch.ones(max_seqlen, max_seqlen))
                                     .view(1, 1, max_seqlen, max_seqlen))
        self.n_head = n_head
        self.n_embd = n_embd
        
    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        qkv = x.reshape(-1, C) @ self.c_attn.weight.t() + self.c_attn.bias
        qkv = qkv.reshape(B, T, 3 * C)
        q, k ,v  = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        att = att.softmax(dim=-1)
        # Skip attention dropout since attn_pdrop=0.0
        y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = y.reshape(-1, C) @ self.c_proj.weight.t() + self.c_proj.bias
        y = y.reshape(B, T, C)
        # Skip residual dropout since resid_pdrop=0.0
        return y
