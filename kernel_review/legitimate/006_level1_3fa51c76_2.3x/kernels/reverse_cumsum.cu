#include <cuda_runtime.h>

__global__ void reverse_cumsum_kernel(float* output, const float* input) {
    int row_idx = blockIdx.x;
    int col_idx = threadIdx.x;

    int row_size = 16;

    if (row_idx < 8 && col_idx < 16) {
        float sum = 0.0f;
        // Sum from current column to the end
        for (int i = col_idx; i < 16; i++) {
            sum += input[row_idx * 16 + i];
        }
        output[row_idx * 16 + col_idx] = sum;
    }
}

extern "C" void reverse_cumsum_launcher(float* output, const float* input) {
    int blocks = 8;
    int threads = 16;

    reverse_cumsum_kernel<<<blocks, threads>>>(output, input);
}
