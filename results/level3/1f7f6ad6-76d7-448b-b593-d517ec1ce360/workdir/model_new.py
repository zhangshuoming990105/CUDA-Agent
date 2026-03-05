import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, cluster_size, feature_size, ghost_clusters):
        super().__init__()

        self.feature_size = feature_size
        self.cluster_size = cluster_size
        self.ghost_clusters = ghost_clusters

        clusters = cluster_size + ghost_clusters
        
        # Initialize parameters to match original model
        self.clusters = nn.Parameter(torch.empty(feature_size, clusters))
        
        # Batch norm parameters (will be loaded from state dict)
        self.batch_norm = nn.BatchNorm1d(clusters)
        
        self.clusters2 = nn.Parameter(torch.empty(1, feature_size, cluster_size))
        
        self.out_dim = self.cluster_size * feature_size

    @torch.compile(backend='inductor', options={'max_autotune': False})
    def _forward_without_custom_kernel(self, x):
        batch_size = x.size(0)
        max_sample = x.size(1)
        
        # Step 1: Reshape and matrix multiply for assignment
        assignment = x.reshape(-1, self.feature_size).matmul(self.clusters)
        
        # Step 2: Batch norm with running stats
        gamma = self.batch_norm.weight
        beta = self.batch_norm.bias
        running_mean = self.batch_norm.running_mean
        running_var = self.batch_norm.running_var
        eps = self.batch_norm.eps
        
        inv_std = torch.rsqrt(running_var + eps)
        assignment = (assignment - running_mean) * inv_std * gamma + beta
        
        # Step 3: Softmax, remove ghosts, reshape
        assignment = assignment.softmax(dim=1)[:, :self.cluster_size].reshape(batch_size, max_sample, self.cluster_size)
        
        # Step 4: Compute a_sum
        a_sum = assignment.sum(dim=1, keepdim=True)
        
        # Step 5: Compute a
        a = a_sum * self.clusters2
        
        # Step 6: Compute vlad using TF32
        vlad = assignment.transpose(1, 2).matmul(x).transpose(1, 2) - a
        
        # Step 7: Reshape for normalization
        vlad_transposed = vlad.permute(0, 2, 1).reshape(batch_size * self.cluster_size, self.feature_size)
        vlad_normalized = vlad_transposed.div(vlad_transposed.norm(dim=1, keepdim=True))
        vlad_normalized = vlad_normalized.reshape(batch_size, self.cluster_size, self.feature_size).permute(0, 2, 1)
        
        # Step 8: Flatten and normalize
        vlad_flat = vlad_normalized.reshape(batch_size, -1)
        vlad_final = vlad_flat.div(vlad_flat.norm(dim=-1, keepdim=True))
        
        return vlad_final

    def forward(self, x, mask=None):
        # Set TF32 globally
        # torch.backends.cuda.matmul.allow_tf32 = True
        # torch.backends.cudnn.allow_tf32 = True
        
        try:
            output = self._forward_without_custom_kernel(x)
            return output
        finally:
            # Reset TF32
            # torch.backends.cuda.matmul.allow_tf32 = False
            # torch.backends.cudnn.allow_tf32 = False
