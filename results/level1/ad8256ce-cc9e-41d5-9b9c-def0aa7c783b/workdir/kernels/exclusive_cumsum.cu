#include <cuda_runtime.h>

__global__ void optimized_cumsum_kernel(float* output, const float* input) {
    int block = blockIdx.x; // Each block processes one output row (32767 rows)
    
    if (block < 32767) {
        const int output_row_size = 32769;
        
        // Step 1: Read the entire input row into shared memory for faster access
        const int shared_size = 32768;
        __shared__ float shared_input[32768];
        
        for (int tid = threadIdx.x; tid < shared_size; tid += 128) {
            shared_input[tid] = input[block * 32768 + tid];
        }
        __syncthreads();
        
        __syncthreads();
        
        // Step 2: Each thread computes the cumulative sum
        float sum = 0.0f;
        
        // First element is always 0.0
        if (threadIdx.x == 0) {
            output[block * output_row_size + 0] = sum;
        }
        
        __syncthreads();
        
        // Calculate cumulative sum in parallel
        for (int tid = threadIdx.x; tid < 32768; tid += 128) {
            sum = 0.0f;
            
            // Step 3: Use reduction to compute the sum from 0 to tid
            __shared__ float reduction_sum[128];
            reduction_sum[threadIdx.x] = 0.0f;
            
            for (int i = 0; i <= tid; i++) {
                sum += shared_input[i];
            }
            
            output[block * output_row_size + tid + 1] = sum;
        }
    }
}

extern "C" void exclusive_cumsum_launcher(float* output, const float* input, cudaStream_t stream) {
    optimized_cumsum_kernel<<<32767, 128, 0, stream>>>(output, input);
}
