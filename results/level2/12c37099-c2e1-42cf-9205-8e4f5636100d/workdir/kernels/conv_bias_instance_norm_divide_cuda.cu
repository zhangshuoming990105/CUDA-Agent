#include <cuda_runtime.h>

__global__ void conv_bias_instance_norm_divide_kernel(float* output, const float* input, const float* bias) {
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    
    // Each block processes one (instance, channel) pair
    int block_size = 128;
    int num_blocks = 128 * 128;  // 128 instances * 128 channels
    int elements_per_block = 126 * 126;
    
    if (idx < num_blocks && tid < block_size) {
        int instance = idx / 128;
        int channel = idx % 128;
        
        float sum = 0.0f;
        float sum_sq = 0.0f;
        
        // Step 1: Calculate mean and variance for this (instance, channel)
        float conv_bias = bias[channel];
        
        for (int i = tid; i < elements_per_block; i += block_size) {
            int linear_idx = instance * (128 * 126 * 126) + channel * (126 * 126) + i;
            float val = input[linear_idx] + conv_bias;
            sum += val;
            sum_sq += val * val;
        }
        
        // Block reduce for sum and sum_sq
        __shared__ float sh_sum[128];
        __shared__ float sh_sum_sq[128];
        sh_sum[tid] = sum;
        sh_sum_sq[tid] = sum_sq;
        __syncthreads();
        
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                sh_sum[tid] += sh_sum[tid + s];
                sh_sum_sq[tid] += sh_sum_sq[tid + s];
            }
            __syncthreads();
        }
        
        float mean = sh_sum[0] / elements_per_block;
        float var = (sh_sum_sq[0] / elements_per_block - mean * mean);
        float inv_std = rsqrt(var + 1e-05);
        
        __syncthreads();
        
        // Step 2: Normalize and divide by 2.0
        float gamma = 1.0f;  // No affine in the model
        float beta = 0.0f;
        
        for (int i = tid; i < elements_per_block; i += block_size) {
            int linear_idx = instance * (128 * 126 * 126) + channel * (126 * 126) + i;
            float val = input[linear_idx] + conv_bias;
            
            float normalized_val = gamma * (val - mean) * inv_std + beta;
            output[linear_idx] = normalized_val / 2.0f;
        }
    }
}

extern "C" void conv_bias_instance_norm_divide_launcher(float* output, const float* input, const float* bias, cudaStream_t stream) {
    int num_blocks = 128 * 128;  // 128 instances * 128 channels
    int block_size = 128;
    
    conv_bias_instance_norm_divide_kernel<<<num_blocks, block_size, 0, stream>>>(output, input, bias);
}
