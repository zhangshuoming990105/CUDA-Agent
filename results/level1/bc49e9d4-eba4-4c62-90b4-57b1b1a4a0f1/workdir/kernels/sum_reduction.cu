#include <cuda_runtime.h>

__global__ void sum_reduction_kernel(const float* __restrict__ input, float* __restrict__ output) {
    int tid = threadIdx.x;
    int block_idx = blockIdx.x;

    const int block_size = 512;
    __shared__ float sum_buffer[512];

    const int outputs_per_block = 32;
    int batch = block_idx;
    int block_col_start = 0;

    // Each block processes one batch and outputs_per_block columns
    for (int block_col = 0; block_col < 4095; block_col += outputs_per_block) {
        // Step 1: Each thread accumulates their share of rows for all 32 columns
        float sum[32] = {0.0f};
        
        for (int row = tid; row < 4096; row += block_size) {
            int row_base = batch * 4096 * 4095 + row * 4095;
            
            for (int col_off = 0; col_off < outputs_per_block; col_off++) {
                int col = block_col + col_off;
                if (col < 4095) {
                    sum[col_off] += input[row_base + col];
                }
            }
        }

        // Step 2: Accumulate sum across threads for each output element
        for (int col_off = 0; col_off < outputs_per_block; col_off++) {
            int col = block_col + col_off;
            
            if (col < 4095) {
                sum_buffer[tid] = sum[col_off];
                __syncthreads();

                for (int s = block_size / 2; s > 0; s >>= 1) {
                    if (tid < s) {
                        sum_buffer[tid] += sum_buffer[tid + s];
                    }
                    __syncthreads();
                }

                if (tid == 0) {
                    output[(batch * 1 + 0) * 4095 + col] = sum_buffer[0];
                }
            }
            __syncthreads();
        }
    }
}

extern "C" void sum_reduction_launcher(const float* input, float* __restrict__ output, cudaStream_t stream) {
    int blocks = 128;  // One block per batch
    sum_reduction_kernel<<<blocks, 512, 512 * sizeof(float), stream>>>(input, output);
}