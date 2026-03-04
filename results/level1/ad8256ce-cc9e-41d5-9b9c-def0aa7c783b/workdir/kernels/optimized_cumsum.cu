#include <cuda_runtime.h>

__global__ void optimized_cumsum_kernel(float* output, const float* input) {
    int row = blockIdx.x; // Each block processes one output row (32767 rows)
    
    if (row < 32767) {
        float sum = 0.0f;
        
        // Output has shape (32767, 32769), input has shape (32768, 32768)
        
        // First element of output row is 0
        output[row * 32769 + 0] = 0.0f;
        
        // Compute cumulative sum for the row
        for (int col = 0; col < 32768; col++) {
            sum += input[row * 32768 + col];
            output[row * 32769 + col + 1] = sum;
        }
    }
}

extern "C" void optimized_cumsum_launcher(float* output, const float* input, cudaStream_t stream) {
    // Use many blocks and let the scheduler handle parallelism
    optimized_cumsum_kernel<<<32767, 1, 0, stream>>>(output, input);
}
