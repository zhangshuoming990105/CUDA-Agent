#include <cuda_runtime.h>

__device__ __forceinline__ float gelu(float x) {
    const float cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
    return x * cdf;
}

__global__ void fused_postprocess_kernel(
    const float* linear_out, float* output) {
    
    int block_idx = blockIdx.x;
    int thread_idx = threadIdx.x;
    
    __shared__ float sm_max[128];
    
    // Each block processes one sample (1024 blocks)
    if (block_idx < 1024) {
        float max_val = -INFINITY;
        int sample_base = block_idx * 8192;
        
        // Each thread processes multiple pool regions
        for (int pool_idx = thread_idx; pool_idx < 512; pool_idx += 128) {
            int start = pool_idx * 16;
            
            // Calculate average of 16 elements
            float sum = 0.0f;
            for (int i = 0; i < 16; i++) {
                sum += linear_out[sample_base + start + i];
            }
            
            float avg = sum / 16.0f;
            float gelu_val = gelu(avg);
            float scaled_val = gelu_val * 2.0f;
            
            if (scaled_val > max_val) {
                max_val = scaled_val;
            }
        }
        
        // Reduce to find max value within block
        sm_max[thread_idx] = max_val;
        __syncthreads();
        
        for (int s = 64; s > 0; s >>= 1) {
            if (thread_idx < s) {
                if (sm_max[thread_idx] < sm_max[thread_idx + s]) {
                    sm_max[thread_idx] = sm_max[thread_idx + s];
                }
            }
            __syncthreads();
        }
        
        if (thread_idx == 0) {
            output[block_idx] = sm_max[0];
        }
    }
}

extern "C" void fused_postprocess_launcher(
    const float* linear_out, float* output,
    cudaStream_t stream) {
    
    dim3 blockDim = dim3(128);
    dim3 gridDim = dim3(1024);
    
    fused_postprocess_kernel<<<gridDim, blockDim, 0, stream>>>(
        linear_out, output);
}