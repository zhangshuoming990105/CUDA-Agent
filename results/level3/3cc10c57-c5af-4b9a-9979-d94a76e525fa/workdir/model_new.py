import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def __init__(self, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels=3, dropout=0.1, emb_dropout=0.1):
        super(ModelNew, self).__init__()
        
        assert image_size % patch_size == 0, "Image dimensions must be divisible by the patch size."
        num_patches = (image_size // patch_size) ** 2
        patch_dim = channels * patch_size ** 2
        
        self.patch_size = patch_size
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.patch_to_embedding = nn.Linear(patch_dim, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)
        
        # Create transformer with batch_first=True
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim, dropout=dropout, batch_first=True),
            num_layers=depth
        )
        
        self.to_cls_token = nn.Identity()
        self.mlp_head = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, num_classes)
        )

    def load_state_dict(self, state_dict):
        # Load weights normally
        return super().load_state_dict(state_dict)

    def forward(self, img):
        p = self.patch_size
        
        # Patch creation
        x = img.unfold(2, p, p).unfold(3, p, p).reshape(img.shape[0], -1, p*p*img.shape[1])
        x = x @ self.patch_to_embedding.weight.T + self.patch_to_embedding.bias
        
        # Add cls token and positional embedding
        cls_tokens = self.cls_token.expand(img.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding
        
        # Use TensorFloat32
        # torch.backends.cuda.matmul.allow_tf32 = True
        
        # Transformer
        x = self.transformer(x)
        
        # torch.backends.cuda.matmul.allow_tf32 = False
        
        # MLP head
        x = x[:, 0]
        x = x @ self.mlp_head[0].weight.T + self.mlp_head[0].bias
        x = x * (0.5 * (1.0 + torch.erf(x / 1.41421356237309504880)))
        x = x @ self.mlp_head[3].weight.T + self.mlp_head[3].bias
        return x