import torch
import torch.nn as nn
import math


# Enable TensorFloat32 for better performance on supported GPUs
torch.set_float32_matmul_precision('high')


class ModelNew(nn.Module):
    """
    Optimized version of the masked self-attention layer using TensorFloat32.
    """

    def __init__(self, n_embd, n_head, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        # output projection
        self.c_proj = nn.Linear(n_embd, n_embd)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer("bias", torch.tril(torch.ones(max_seqlen, max_seqlen, dtype=torch.bool))
                                     .view(1, 1, max_seqlen, max_seqlen))
        self.n_head = n_head
        self.n_embd = n_embd

    @torch.compile(backend='inductor')
    def forward(self, x):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)
        head_dim = C // self.n_head

        # Step 1: Calculate q, k, v using linear projection
        qkv = torch.addmm(self.c_attn.bias, x.reshape(B*T, C), self.c_attn.weight.t())
        qkv = qkv.reshape(B, T, 3*C)
        
        # Step 2: Split into q, k, v
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Step 3: Reshape and transpose for multi-head attention
        q = q.reshape(B, T, self.n_head, head_dim).permute(0, 2, 1, 3)  # (B, nh, T, hs)
        k = k.reshape(B, T, self.n_head, head_dim).permute(0, 2, 1, 3)  # (B, nh, T, hs)
        v = v.reshape(B, T, self.n_head, head_dim).permute(0, 2, 1, 3)  # (B, nh, T, hs)

        # Step 4: Compute attention scores using TF32
        att = q @ k.transpose(-1, -2)
        att *= 1.0 / math.sqrt(head_dim)

        # Step 5: Apply causal mask and relu
        att.masked_fill_(~self.bias[:, :, :T, :T], float('-inf'))
        att = att.clamp_min(0.0)

        # Step 6: Compute output using TF32
        y = att @ v

        # Step 7: Re-assemble all head outputs
        y = y.permute(0, 2, 1, 3).reshape(B, T, C)

        return y