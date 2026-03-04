#include <cuda_runtime.h>

__global__ void fused_cumsum_kernel(float* output, const float* input) {
    int block = blockIdx.x;  // Each block processes one output row (32767 rows)
    int tid = threadIdx.x;
    
    if (block < 32767 && tid < 128) {
        const int output_col_size = 32769;
        const int input_col_size = 32768;
        
        float sum = 0.0f;
        
        // Step 1: Each thread processes every 128th column in the output row
        for (int col = tid; col < output_col_size; col += 128) {
            sum = 0.0f;
            if (col == 0) {
                // First column is always 0
                output[block * output_col_size + 0] = 0.0f;
            } else if (col <= input_col_size) {
                // Sum from input[0] to input[col-1]
                for (int i = 0; i < col; i++) {
                    sum += input[block * input_col_size + i];
                }
                output[block * output_col_size + col] = sum;
            }
        }
    }
}

extern "C" void fused_cumsum_launcher(float* output, const float* input, cudaStream_t stream) {
    fused_cumsum_kernel<<<32767, 128, 0, stream>>>(output, input);
}
