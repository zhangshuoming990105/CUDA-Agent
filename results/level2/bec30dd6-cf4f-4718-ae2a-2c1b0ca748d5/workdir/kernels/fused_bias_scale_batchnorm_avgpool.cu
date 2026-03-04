#include <cuda_runtime.h>

__global__ void fused_bias_scale_batchnorm_avgpool_kernel(
    const float* input,
    const float* bias,
    const float scale_factor,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    const float eps,
    float* output) {
    
    const int block_idx = blockIdx.x;
    const int thread_idx = threadIdx.x;
    
    // Output is (batch_size, channels, 1, 1, 1)
    const int batch_size = 16;
    const int channels = 128;
    const int output_size = batch_size * channels;
    
    // For each block, process one (batch, channel) pair
    if (block_idx < output_size) {
        const int b = block_idx / channels;  // batch index
        const int c = block_idx % channels;  // channel index
        
        // Input dimensions after transposed conv:
        // N:16, C:128, D:16 + 5 -1 = 20, H:32 +5 -1=36, W:32 +5 -1=36
        const int d_size = 20;
        const int h_size = 36;
        const int w_size = 36;
        const int feature_size = d_size * h_size * w_size;
        const int elements_per_thread = (feature_size + 128 - 1) / 128;
        
        float sum = 0.0f;
        
        // Step 1: Load parameters
        float ct_bias = bias[c];
        float r_mean = running_mean[c];
        float r_var = running_var[c];
        float inv_std = rsqrt(r_var + eps);
        float gamma_val = gamma[c];
        float beta_val = beta[c];
        
        // Step 2: Each thread processes part of the feature map
        __shared__ float sm_sum[128];
        
        for (int i = thread_idx; i < feature_size; i += 128) {
            const int base_idx = b * 128 * d_size * h_size * w_size + c * d_size * h_size * w_size;
            float val = input[base_idx + i];
            
            // Apply bias, scale, and batch norm
            val += ct_bias;
            val *= scale_factor;
            val = (val - r_mean) * inv_std * gamma_val + beta_val;
            
            sm_sum[thread_idx] += val;
        }
        
        // Step 3: Accumulate sum across threads in the block using reduction
        sm_sum[thread_idx] = 0.0f;
        for (int i = thread_idx; i < feature_size; i += 128) {
            const int base_idx = b * 128 * d_size * h_size * w_size + c * d_size * h_size * w_size;
            float val = input[base_idx + i];
            
            // Apply bias, scale, and batch norm
            val += ct_bias;
            val *= scale_factor;
            val = (val - r_mean) * inv_std * gamma_val + beta_val;
            
            sm_sum[thread_idx] += val;
        }
        __syncthreads();
        
        for (int s = 64; s > 0; s >>= 1) {
            if (thread_idx < s) {
                sm_sum[thread_idx] += sm_sum[thread_idx + s];
            }
            __syncthreads();
        }
        
        if (thread_idx == 0) {
            output[block_idx] = sm_sum[0] / static_cast<float>(feature_size);
        }
    }
}

extern "C" void fused_bias_scale_batchnorm_avgpool_launcher(
    const float* input,
    const float* bias,
    const float scale_factor,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    const float eps,
    float* output,
    cudaStream_t stream) {
    
    const int batch_size = 16;
    const int channels = 128;
    const int output_size = batch_size * channels;
    
    const int blocks = output_size;
    const int threads_per_block = 128;
    
    fused_bias_scale_batchnorm_avgpool_kernel<<<blocks, threads_per_block, 0, stream>>>(
        input, bias, scale_factor, running_mean, running_var, gamma, beta, eps, output
    );
}
