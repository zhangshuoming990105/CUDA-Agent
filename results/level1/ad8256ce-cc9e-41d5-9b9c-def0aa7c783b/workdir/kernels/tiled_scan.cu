#include <cuda_runtime.h>

__global__ void tile_scan_kernel(float* output, const float* input) {
    int block = blockIdx.x; // Each block processes one output row
    const int block_size = 1024;
    
    __shared__ float smem[1024];

    if (block < 32767) {
        float total_sum = 0.0f;
        
        // Step 1: Compute partial sums for each tile
        for (int tile = 0; tile < 33; tile++) { // 32*1024 = 32768 + 1 = 32769
            int start_col = tile * block_size;
            
            // Load data into shared memory
            if (threadIdx.x < block_size) {
                int col = start_col + threadIdx.x;
                float val = 0.0f;
                
                if (col == 0) {
                    val = 0.0f;
                } else if (col <= 32768) {
                    val = input[block * 32768 + (col - 1)];
                } else {
                    val = 0.0f;
                }
                
                smem[threadIdx.x] = val;
                __syncthreads();

                // Perform exclusive scan on the tile
                for (int step = 1; step < block_size; step <<= 1) {
                    float prev = 0.0f;
                    if (step <= threadIdx.x) {
                        prev = smem[threadIdx.x - step];
                    }
                    __syncthreads();
                    if (step <= threadIdx.x) {
                        smem[threadIdx.x] += prev;
                    }
                    __syncthreads();
                }

                // Write output with total_sum
                float current_val = smem[threadIdx.x];
                __syncthreads();
                
                if (col < 32769) {
                    output[block * 32769 + col] = total_sum + current_val;
                }
            }
            
            // Update total_sum for next tile
            if (threadIdx.x == block_size - 1 && tile < 32) {
                int col = start_col + threadIdx.x;
                if (col <= 32768) {
                    total_sum += input[block * 32768 + (col)];
                } else {
                    total_sum += 0.0f;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" void tiled_scan_launcher(float* output, const float* input, cudaStream_t stream) {
    tile_scan_kernel<<<32767, 1024, 0, stream>>>(output, input);
}
