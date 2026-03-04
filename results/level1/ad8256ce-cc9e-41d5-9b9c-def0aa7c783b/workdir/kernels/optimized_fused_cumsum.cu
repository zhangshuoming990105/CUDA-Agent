#include <cuda_runtime.h>

__global__ void optimized_fused_cumsum_kernel(float* output, const float* input) {
    int row = blockIdx.x;
    int col = threadIdx.x;
    int block_size = 1024;
    
    // Each block processes one row, using scan algorithm
    if (row < 32767 && col < block_size) {
        __shared__ float scan_array[1024];
        
        // Step 1: Load input into shared memory
        scan_array[col] = 0.0f;
        
        if (col < 32769) {
            if (col == 0) {
                scan_array[col] = 0.0f;
            } else if (col <= 32768) {
                scan_array[col] = input[row * 32768 + (col - 1)];
            } else {
                scan_array[col] = 0.0f;
            }
        }
        __syncthreads();
        
        // Step 2: Exclusive scan
        for (int step = 1; step < block_size; step <<= 1) {
            float prev = 0.0f;
            if (step <= col) {
                prev = scan_array[col - step];
            }
            __syncthreads();
            if (step <= col) {
                scan_array[col] += prev;
            }
            __syncthreads();
        }
        
        // Step 3: Write output
        if (col < 32769) {
            output[row * 32769 + col] = scan_array[col];
        }
    }
}

extern "C" void optimized_fused_cumsum_launcher(float* output, const float* input, cudaStream_t stream) {
    optimized_fused_cumsum_kernel<<<32767, 1024, 0, stream>>>(output, input);
}
