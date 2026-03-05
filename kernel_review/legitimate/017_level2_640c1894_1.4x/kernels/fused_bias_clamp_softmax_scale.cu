// Optimized CUDA kernel for fused bias addition, clamping, spatial softmax, and scaling
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_bias_clamp_softmax_scale_kernel(float* output, const float* input, const float* bias, const float* scale) {
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = 512;
    
    // Each block processes one (batch, channel) pair
    int blocks = 32 * 64;  // 32 batches, 64 channels
    if (idx < blocks && tid < 512) {
        int b = idx / 64;
        int c = idx % 64;
        
        int spatial_size = 32 * 64 * 64;  // 32 depth, 64 height, 64 width
        float scale_val = scale[c];  // Simplified indexing since scale is (1, 64, 1, 1, 1)
        float bias_val = bias[c];    // Bias is (64)
        
        // Step 1: Calculate maximum value using reduction
        float max_val = -INFINITY;
        for (int i = tid; i < spatial_size; i += block_size) {
            int linear_idx = b * 64 * 32 * 64 * 64 + c * 32 * 64 * 64 + i;
            float val = input[linear_idx] + bias_val;  // Add bias first
            val = min(max(val, 0.0f), 1.0f);  // Clamp
            max_val = max(max_val, val);
        }
        
        __shared__ float smem_max[512];
        smem_max[tid] = max_val;
        __syncthreads();
        
        for (int s = block_size / 2; s > 0; s >>= 1) {
            if (tid < s) {
                smem_max[tid] = max(smem_max[tid], smem_max[tid + s]);
            }
            __syncthreads();
        }
        
        max_val = smem_max[0];
        __syncthreads();
        
        // Step 2: Compute sum of exponentials using reduction
        __shared__ float smem_sum[512];
        smem_sum[tid] = 0.0f;
        __syncthreads();
        
        float sum_exp_val = 0.0f;
        for (int i = tid; i < spatial_size; i += block_size) {
            int linear_idx = b * 64 * 32 * 64 * 64 + c * 32 * 64 * 64 + i;
            float val = input[linear_idx] + bias_val;  // Add bias first
            val = min(max(val, 0.0f), 1.0f);  // Clamp
            sum_exp_val += exp(val - max_val);
        }
        
        smem_sum[tid] = sum_exp_val;
        __syncthreads();
        
        for (int s = block_size / 2; s > 0; s >>= 1) {
            if (tid < s) {
                smem_sum[tid] += smem_sum[tid + s];
            }
            __syncthreads();
        }
        
        float total_sum = smem_sum[0];
        float log_sum = log(total_sum) + max_val;
        
        // Step 3: Compute softmax and multiply by scale
        for (int i = tid; i < spatial_size; i += block_size) {
            int linear_idx = b * 64 * 32 * 64 * 64 + c * 32 * 64 * 64 + i;
            float val = input[linear_idx] + bias_val;  // Add bias first
            val = min(max(val, 0.0f), 1.0f);  // Clamp
            
            float softmax_val = exp(val - log_sum);
            output[linear_idx] = softmax_val * scale_val;
        }
    }
}

extern "C" void fused_bias_clamp_softmax_scale_launcher(float* output, const float* input, const float* bias, const float* scale) {
    int blocks = 32 * 64;  // 32 batches, 64 channels
    fused_bias_clamp_softmax_scale_kernel<<<blocks, 512>>>(output, input, bias, scale);
}