#include <cuda_runtime.h>

__global__ void fused_row_cumsum_kernel(float* output, const float* input) {
    int row = blockIdx.x;  // Each block processes one output row (0 to 32766)
    int tid = threadIdx.x;

    if (row < 32767 && tid < 128) {
        const int output_cols = 32769;
        
        float sum = 0.0f;
        
        // Step 1: Each thread processes every 128th column
        for (int col = tid; col < output_cols; col += 128) {
            sum = 0.0f;
            if (col == 0) {
                output[row * output_cols + col] = 0.0f;
            } else if (col <= 32768) {
                // Sum from input[row, 0] to input[row, col-1]
                for (int i = 0; i < col; i++) {
                    sum += input[row * 32768 + i];
                }
                output[row * output_cols + col] = sum;
            }
        }
    }
}

extern "C" void fused_row_cumsum_launcher(float* output, const float* input, cudaStream_t stream) {
    fused_row_cumsum_kernel<<<32767, 128, 0, stream>>>(output, input);
}
