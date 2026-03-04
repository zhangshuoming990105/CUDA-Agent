#include <cuda_runtime.h>
#include <cmath>

__global__ void global_avg_pool_kernel(float* channel_vals, const float* conv_out) {
    int idx = blockIdx.x; // Each block processes one sample's one channel (16*128 blocks)
    int tid = threadIdx.x;
    
    if (idx < 16 * 128 && tid < 1024) {
        int sample = idx / 128;
        int channel = idx % 128;
        
        const int output_size = 514 * 514; // 264196
        const int base = sample * 128 * output_size + channel * output_size;
        
        // Calculate global average pooling using vectorization
        float sum = 0.0f;
        for (int i = tid * 4; i < output_size; i += 1024 * 4) {
            float4 val = *(float4*)(conv_out + base + i);
            sum += val.x + val.y + val.z + val.w;
        }
        
        // Reduction within block using shared memory
        __shared__ float sm_sum[1024];
        sm_sum[tid] = sum;
        __syncthreads();
        
        for (int s = 512; s > 0; s >>= 1) {
            if (tid < s) {
                sm_sum[tid] += sm_sum[tid + s];
            }
            __syncthreads();
        }
        
        if (tid == 0) {
            channel_vals[idx] = sm_sum[0] / output_size;
        }
    }
}

__global__ void log_sum_exp_multiply_kernel(float* output, const float* channel_vals) {
    int idx = blockIdx.x; // Each block processes one sample
    int tid = threadIdx.x;
    
    if (idx < 16 && tid < 32) {
        const int base = idx * 128;
        
        // Step 1: Find maximum value across 128 channels
        float max_val = -INFINITY;
        
        for (int i = tid; i < 128; i += 32) {
            max_val = max(max_val, channel_vals[base + i]);
        }
        
        // Block-wise reduction for max_val
        __shared__ float sm_max[32];
        sm_max[tid] = max_val;
        __syncthreads();
        
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                sm_max[tid] = max(sm_max[tid], sm_max[tid + s]);
            }
            __syncthreads();
        }
        
        float block_max = sm_max[0];
        
        // Step 2: Calculate sum of exponentials
        float sum_exp = 0.0f;
        
        for (int i = tid; i < 128; i += 32) {
            sum_exp += exp(channel_vals[base + i] - block_max);
        }
        
        __shared__ float sm_sum[32];
        sm_sum[tid] = sum_exp;
        __syncthreads();
        
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                sm_sum[tid] += sm_sum[tid + s];
            }
            __syncthreads();
        }
        
        if (tid == 0) {
            float log_sum = block_max + log(sm_sum[0]);
            output[idx * 1 + 0] = log_sum * 10.0f;
        }
    }
}

extern "C" void fused_postprocessing_launcher(float* output, const float* conv_out) {
    // First pass: global average pooling
    dim3 blocks1 = dim3(16 * 128); // 2048 blocks
    dim3 threads1 = dim3(1024);
    
    float* channel_vals;
    cudaMalloc(&channel_vals, 16 * 128 * sizeof(float));
    
    global_avg_pool_kernel<<<blocks1, threads1>>>(channel_vals, conv_out);
    
    // Second pass: log-sum-exp and multiplication
    dim3 blocks2 = dim3(16); // 16 blocks
    dim3 threads2 = dim3(32);
    
    log_sum_exp_multiply_kernel<<<blocks2, threads2>>>(output, channel_vals);
    
    cudaFree(channel_vals);
}