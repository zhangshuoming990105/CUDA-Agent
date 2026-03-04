#include <cuda_runtime.h>

__global__ void l1_normalization_kernel(float* output, const float* input) {
    __shared__ float sum_sh[1024];
    
    int tid = threadIdx.x;
    int block_id = blockIdx.x;
    
    // Initialize shared memory
    sum_sh[tid] = 0.0f;
    __syncthreads();
    
    if (block_id < 8192 && tid < 1024) {
        float sum_val = 0.0f;
        
        // Step 1: Calculate sum of absolute values using 1024 threads per block
        int start = block_id * 65535;
        
        // Each thread processes multiple elements
        for (int i = tid; i < 65535; i += 1024) {
            sum_val += fabs(input[start + i]);
        }
        
        // Reduce sum across threads in the block using shared memory
        sum_sh[tid] = sum_val;
        __syncthreads();
        
        for (int s = 512; s > 0; s >>= 1) {
            if (tid < s) {
                sum_sh[tid] += sum_sh[tid + s];
            }
            __syncthreads();
        }
        
        __syncthreads();
        
        // Step 2: Compute mean for this block
        float mean_val = sum_sh[0] / 65535.0f;
        __syncthreads();
        
        // Step 3: Normalize each element by mean
        for (int i = tid; i < 65535; i += 1024) {
            int idx = start + i;
            output[idx] = input[idx] / mean_val;
        }
    }
}

// C-interface launcher
extern "C" void l1_normalization_launcher(
    float* output,
    const float* input,
    cudaStream_t stream
) {
    l1_normalization_kernel<<<8192, 1024, 0, stream>>>(output, input);
}
