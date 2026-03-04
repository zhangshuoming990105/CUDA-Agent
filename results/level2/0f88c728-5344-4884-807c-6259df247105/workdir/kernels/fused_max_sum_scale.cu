#include <cuda_runtime.h>

__global__ void fused_max_sum_scale_kernel(float* output, const float* input, float scale_factor) {
    int tid = blockIdx.x * 1024 + threadIdx.x;
    int total_elements = 128 * 16384; // 128 batches, 32768/2 elements after max pool
    
    __shared__ float sum_buffer[1024];
    
    if (threadIdx.x < 1024 && blockIdx.x < 128) {
        sum_buffer[threadIdx.x] = 0.0f;
        
        for (int i = threadIdx.x; i < 16384; i += 1024) {
            int idx0 = blockIdx.x * 32768 + i * 2;
            int idx1 = idx0 + 1;
            
            float val0 = input[idx0];
            float val1 = input[idx1];
            
            sum_buffer[threadIdx.x] += max(val0, val1);
        }
        
        __syncthreads();
        
        for (int s = 512; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sum_buffer[threadIdx.x] += sum_buffer[threadIdx.x + s];
            }
            __syncthreads();
        }
        
        if (threadIdx.x == 0) {
            output[blockIdx.x] = sum_buffer[0] * scale_factor;
        }
    }
}

extern "C" void fused_max_sum_scale_launcher(float* output, const float* input, float scale_factor, cudaStream_t stream) {
    fused_max_sum_scale_kernel<<<128, 1024, 0, stream>>>(output, input, scale_factor);
}