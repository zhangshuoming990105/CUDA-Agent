#include <cuda_runtime.h>

__global__ void instance_norm_optimized_kernel(const float* x, float* output) {
    const int batch_size = 112;
    const int features = 64;
    const int height = 512;
    const int width = 512;
    const int spatial_size = height * width;
    
    const int block_idx = blockIdx.x; // Each block processes one (instance, feature) pair
    const int thread_idx = threadIdx.x;
    
    __shared__ float sum[1024];
    __shared__ float sum_sq[1024];
    
    if (block_idx < batch_size * features) {
        const int instance = block_idx / features;
        const int feature = block_idx % features;
        
        const float* x_instance_feature = x + instance * features * spatial_size + feature * spatial_size;
        
        // Step 1: Initialize shared memory
        sum[thread_idx] = 0.0f;
        sum_sq[thread_idx] = 0.0f;
        __syncthreads();
        
        // Step 2: Parallel reduction to compute sum and sum_sq
        for (int i = thread_idx; i < spatial_size; i += 1024) {
            float val = x_instance_feature[i];
            sum[thread_idx] += val;
            sum_sq[thread_idx] += val * val;
        }
        __syncthreads();
        
        for (int s = 512; s > 0; s >>= 1) {
            if (thread_idx < s) {
                sum[thread_idx] += sum[thread_idx + s];
                sum_sq[thread_idx] += sum_sq[thread_idx + s];
            }
            __syncthreads();
        }
        
        float mean = sum[0] / spatial_size;
        float var = (sum_sq[0] / spatial_size) - mean * mean;
        float inv_std = rsqrt(var + 1e-05f);
        
        // Step 3: Parallel normalize
        for (int i = thread_idx; i < spatial_size; i += 1024) {
            int output_idx = instance * features * spatial_size + feature * spatial_size + i;
            output[output_idx] = (x_instance_feature[i] - mean) * inv_std;
        }
    }
}

extern "C" void instance_norm_optimized_launcher(const float* x, float* output) {
    const int blocks = 112 * 64;
    const int threads = 1024;
    instance_norm_optimized_kernel<<<blocks, threads>>>(x, output);
}
