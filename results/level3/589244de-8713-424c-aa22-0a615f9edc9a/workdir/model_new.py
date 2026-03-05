import torch
import torch.nn as nn
import math

class ModelNew(nn.Module):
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
        
        # Enable TF32 and use FP16 for matrix multiplication
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        # Convert to FP16 for faster computation
        x_fp16 = x.half()
        attn_weight_fp16 = self.c_attn.weight.half()
        attn_bias_fp16 = self.c_attn.bias.half()
        proj_weight_fp16 = self.c_proj.weight.half()
        proj_bias_fp16 = self.c_proj.bias.half()

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        qkv = x_fp16 @ attn_weight_fp16.T + attn_bias_fp16
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape and transpose
        k = k.view(B, T, self.n_head, C // self.n_head).permute(0, 2, 1, 3) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).permute(0, 2, 1, 3) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).permute(0, 2, 1, 3) # (B, nh, T, hs)

        # causal self-attention with TF32
        attn_weights = q @ k.transpose(-1, -2)
        attn_weights = attn_weights / math.sqrt(k.size(-1))
        
        # Convert mask to FP16
        bias_fp16 = self.bias[:,:,:T,:T].half()
        
        # Mask
        attn_weights = attn_weights.masked_fill(bias_fp16 == 0, float('-inf'))
        
        # Softmax
        attn_weights = attn_weights.softmax(dim=-1)
        
        # Attention output with TF32
        attn_output = attn_weights @ v
        
        # Reshape
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous().view(B, T, C)
        
        # Output projection with TF32
        y_fp16 = attn_output @ proj_weight_fp16.T + proj_bias_fp16
        
        # Convert back to FP32
        y = y_fp16.float()
        
        # Disable TF32
        # torch.backends.cuda.matmul.allow_tf32 = False
        # torch.backends.cudnn.allow_tf32 = False
        
        return y
