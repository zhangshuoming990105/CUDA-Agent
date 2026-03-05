#include <cuda_runtime.h>

__global__ void fused_norm_add_mul_kernel(float* output, const float* x, const float* y, float eps) {
    int idx = blockIdx.x;  // Each block processes one instance
    int tid = threadIdx.x;
    
    __shared__ float sm_sum[1024];
    __shared__ float sm_sq_sum[1024];
    
    if (idx < 1024 && tid < 1024) {
        // Step 1: Initialize shared memory
        sm_sum[tid] = 0.0f;
        sm_sq_sum[tid] = 0.0f;
        __syncthreads();
        
        // Step 2: Each thread processes multiple features
        float sum_val = 0.0f;
        float sq_sum_val = 0.0f;
        
        for (int i = tid; i < 8192; i += 1024) {
            float val = x[idx * 8192 + i];
            sum_val += val;
            sq_sum_val += val * val;
        }
        
        sm_sum[tid] = sum_val;
        sm_sq_sum[tid] = sq_sum_val;
        __syncthreads();
        
        // Step 3: Reduce within block to find mean and variance
        for (int s = 512; s > 0; s >>= 1) {
            if (tid < s) {
                sm_sum[tid] += sm_sum[tid + s];
                sm_sq_sum[tid] += sm_sq_sum[tid + s];
            }
            __syncthreads();
        }
        
        float mean = sm_sum[0] / 8192.0f;
        float var = (sm_sq_sum[0] / 8192.0f) - mean * mean;
        float inv_std = rsqrt(var + eps);
        __syncthreads();
        
        // Step 4: Each thread normalizes its features and applies addition/multiplication
        for (int i = tid; i < 8192; i += 1024) {
            int flat_idx = idx * 8192 + i;
            float val = x[flat_idx];
            float normalized = (val - mean) * inv_std;
            float y_val = y[flat_idx];
            output[flat_idx] = (normalized + y_val) * y_val;
        }
    }
}

extern "C" void fused_norm_add_mul_launcher(float* output, const float* x, const float* y, float eps, cudaStream_t stream) {
    fused_norm_add_mul_kernel<<<1024, 1024, 0, stream>>>(output, x, y, eps);
}
