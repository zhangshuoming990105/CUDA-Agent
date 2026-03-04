#include <cuda_runtime.h>

__global__ void adaptive_avgpool_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    
    // Input size: N=10, C=2048, H=7, W=7
    // Output size: N=10, C=2048, H=1, W=1
    
    int output_size = 10 * 2048 * 1 * 1;
    
    if (idx < output_size) {
        int n = idx / 2048;
        int c = idx % 2048;
        
        float sum = 0.0f;
        for (int h = 0; h < 7; h++) {
            for (int w = 0; w < 7; w++) {
                int input_idx = n * 2048 * 7 * 7 + c * 7 * 7 + h * 7 + w;
                sum += input[input_idx];
            }
        }
        
        output[idx] = sum / 49.0f;
    }
}

extern "C" void adaptive_avgpool_launcher(float* output, const float* input, cudaStream_t stream) {
    int blocks = (10 * 2048 + 256 - 1) / 256;
    adaptive_avgpool_kernel<<<blocks, 256, 0, stream>>>(output, input);
}
