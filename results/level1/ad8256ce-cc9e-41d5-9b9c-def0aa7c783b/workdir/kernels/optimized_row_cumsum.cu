#include <cuda_runtime.h>

__global__ void row_cumsum_kernel(float* output, const float* input) {
    int block = blockIdx.x; // Each block processes one output row (0 to 32766)
    
    if (block < 32767) {
        float sum = 0.0f;
        
        // First element of each output row is 0.0
        output[block * 32769 + 0] = 0.0f;
        
        // Compute cumulative sum for the rest of the row
        for (int col = 0; col < 32768; col++) {
            sum += input[block * 32768 + col];
            output[block * 32769 + (col + 1)] = sum;
        }
    }
}

extern "C" void row_cumsum_launcher(float* output, const float* input, cudaStream_t stream) {
    // Use many blocks and few threads per block for concurrent execution
    row_cumsum_kernel<<<32767, 1, 0, stream>>>(output, input);
}
