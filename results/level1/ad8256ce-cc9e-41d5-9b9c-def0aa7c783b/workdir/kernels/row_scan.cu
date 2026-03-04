#include <cuda_runtime.h>

__global__ void row_scan_kernel(float* output, const float* input) {
    int block = blockIdx.x; // Each block processes one output row
    int tid = threadIdx.x;
    
    const int block_size = 1024;
    __shared__ float smem[1024];

    if (block < 32767) {
        float partial_sum = 0.0f;
        
        // Step 1: Compute partial sums for this thread
        for (int i = 0; i < tid; i += block_size) {
            if (i < 32768) {
                partial_sum += input[block * 32768 + i];
            }
        }
        
        smem[tid] = partial_sum;
        __syncthreads();
        
        // Step 2: Exclusive scan on partial sums
        for (int step = 1; step < block_size; step <<= 1) {
            float prev = 0.0f;
            if (step <= tid) {
                prev = smem[tid - step];
            }
            __syncthreads();
            if (step <= tid) {
                smem[tid] += prev;
            }
            __syncthreads();
        }
        
        // Step 3: Compute the full sum for each column
        float total_sum = smem[tid];
        
        for (int col = tid; col < 32768; col += block_size) {
            // Write to output: output[block, col+1] = sum_{i=0 to col} input[block, i]
            output[block * 32769 + (col + 1)] = total_sum;
            
            // Update total_sum for next iteration
            if (col + block_size < 32768) {
                total_sum += input[block * 32768 + (col + block_size)];
            }
        }
        
        // Write the zero at the beginning
        if (tid == 0) {
            output[block * 32769 + 0] = 0.0f;
        }
    }
}

extern "C" void row_scan_launcher(float* output, const float* input, cudaStream_t stream) {
    row_scan_kernel<<<32767, 1024, 0, stream>>>(output, input);
}
