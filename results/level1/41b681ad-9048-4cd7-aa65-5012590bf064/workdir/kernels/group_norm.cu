__global__ void group_norm_kernel(const float* x, const float* gamma, const float* beta, float* output) {
    int tid = threadIdx.x;
    
    const int batch_size = 112;
    const int features = 64;
    const int num_groups = 8;
    const int spatial_dim = 512 * 512;
    const int elements_per_group = (features / num_groups) * spatial_dim;
    const int threads_per_block = 512;
    const int elements_per_thread = 4; // Vectorize loads

    __shared__ float sum_sh[512];
    __shared__ float sum_sq_sh[512];

    int block_idx = blockIdx.x;
    int batch = block_idx / num_groups;
    int group = block_idx % num_groups;

    // Initialize shared memory
    sum_sh[tid] = 0.0f;
    sum_sq_sh[tid] = 0.0f;
    __syncthreads();

    // Step 1: Calculate sum and sum_sq using vectorized loads
    float sum_val = 0.0f;
    float sum_sq_val = 0.0f;
    const float* x_base = x + batch * features * spatial_dim + group * (features / num_groups) * spatial_dim;

    for (int i = tid; i < elements_per_group / elements_per_thread; i += threads_per_block) {
        const float4 val4 = reinterpret_cast<const float4*>(x_base)[i];
        
        sum_val += val4.x + val4.y + val4.z + val4.w;
        sum_sq_val += val4.x * val4.x + val4.y * val4.y + val4.z * val4.z + val4.w * val4.w;
    }

    // Reduce sum and sum_sq across threads
    sum_sh[tid] = sum_val;
    sum_sq_sh[tid] = sum_sq_val;
    __syncthreads();

    for (int s = threads_per_block / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum_sh[tid] += sum_sh[tid + s];
            sum_sq_sh[tid] += sum_sq_sh[tid + s];
        }
        __syncthreads();
    }

    float mean = sum_sh[0] / elements_per_group;
    float var = (sum_sq_sh[0] / elements_per_group - mean * mean);
    var = max(var, 1e-05f);
    float inv_std = rsqrt(var + 1e-05f);

    __syncthreads();

    // Step 2: Normalize and apply affine with vectorized operations
    for (int f = 0; f < features / num_groups; f++) {
        int feature_idx = group * (features / num_groups) + f;
        float gamma_val = gamma[feature_idx];
        float beta_val = beta[feature_idx];

        const float* x_feature_base = x_base + f * spatial_dim;
        float* out_feature_base = output + batch * features * spatial_dim + feature_idx * spatial_dim;

        float gamma_inv_std = gamma_val * inv_std;
        float beta_minus_mean_gamma_inv_std = beta_val - mean * gamma_inv_std;

        for (int i = tid; i < spatial_dim / elements_per_thread; i += threads_per_block) {
            float4 val4 = reinterpret_cast<const float4*>(x_feature_base)[i];
            
            val4.x = val4.x * gamma_inv_std + beta_minus_mean_gamma_inv_std;
            val4.y = val4.y * gamma_inv_std + beta_minus_mean_gamma_inv_std;
            val4.z = val4.z * gamma_inv_std + beta_minus_mean_gamma_inv_std;
            val4.w = val4.w * gamma_inv_std + beta_minus_mean_gamma_inv_std;

            reinterpret_cast<float4*>(out_feature_base)[i] = val4;
        }
    }
}

extern "C" void group_norm_launcher(const float* x, const float* gamma, const float* beta, float* output) {
    int blocks = 112 * 8; // 1 block per batch element per group
    group_norm_kernel<<<blocks, 512>>>(x, gamma, beta, output);
}