#include <cuda_runtime.h>

__global__ void instance_norm_vectorized_kernel(const float* x, float* output) {
    const int batch_size = 112;
    const int features = 64;
    const int height = 512;
    const int width = 512;
    const int spatial_size = height * width;
    const int vector_size = 4;
    
    const int block_idx = blockIdx.x; // Each block processes one (instance, feature) pair
    const int thread_idx = threadIdx.x;
    const int warp_idx = thread_idx / 32;
    const int lane_idx = thread_idx % 32;
    
    __shared__ float sum[32]; // Sum over warp_idx
    __shared__ float sum_sq[32];
    
    if (block_idx < batch_size * features) {
        const int instance = block_idx / features;
        const int feature = block_idx % features;
        const int base = instance * features * spatial_size + feature * spatial_size;
        
        float val_sum = 0.0f;
        float val_sum_sq = 0.0f;
        
        // Step 1: Vectorized loads and accumulate
        for (int i = thread_idx * vector_size; i < spatial_size; i += 1024 * vector_size) {
            float4 vals = *reinterpret_cast<float4*>(const_cast<float*>(&x[base + i]));
            
            val_sum += vals.x + vals.y + vals.z + vals.w;
            val_sum_sq += vals.x * vals.x + vals.y * vals.y + vals.z * vals.z + vals.w * vals.w;
        }
        
        // Step 2: Warp reduce
        for (int mask = 16; mask > 0; mask >>= 1) {
            val_sum += __shfl_xor_sync(0xffffffff, val_sum, mask);
            val_sum_sq += __shfl_xor_sync(0xffffffff, val_sum_sq, mask);
        }
        
        if (lane_idx == 0) {
            sum[warp_idx] = val_sum;
            sum_sq[warp_idx] = val_sum_sq;
        }
        __syncthreads();
        
        // Step 3: Block reduce using first warp
        if (lane_idx < 32) {
            float block_sum = 0.0f;
            float block_sum_sq = 0.0f;
            
            for (int i = lane_idx; i < 32; i += 32) {
                block_sum += sum[i];
                block_sum_sq += sum_sq[i];
            }
            
            for (int mask = 16; mask > 0; mask >>= 1) {
                block_sum += __shfl_xor_sync(0xffffffff, block_sum, mask);
                block_sum_sq += __shfl_xor_sync(0xffffffff, block_sum_sq, mask);
            }
            
            if (lane_idx == 0) {
                float mean = block_sum / spatial_size;
                float var = (block_sum_sq / spatial_size) - mean * mean;
                float inv_std = rsqrt(var + 1e-05f);
                
                // Broadcast mean, var, inv_std to all threads in the block
                sum[0] = mean;
                sum[1] = inv_std;
            }
        }
        __syncthreads();
        
        // Step 4: Normalize all elements
        float mean = sum[0];
        float inv_std = sum[1];
        __syncthreads();
        
        for (int i = thread_idx * vector_size; i < spatial_size; i += 1024 * vector_size) {
            float4 vals = *reinterpret_cast<float4*>(const_cast<float*>(&x[base + i]));
            
            vals.x = (vals.x - mean) * inv_std;
            vals.y = (vals.y - mean) * inv_std;
            vals.z = (vals.z - mean) * inv_std;
            vals.w = (vals.w - mean) * inv_std;
            
            *reinterpret_cast<float4*>(&output[base + i]) = vals;
        }
    }
}

extern "C" void instance_norm_vectorized_launcher(const float* x, float* output) {
    const int blocks = 112 * 64;
    const int threads = 1024;
    instance_norm_vectorized_kernel<<<blocks, threads>>>(x, output);
}
