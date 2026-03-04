#include <cuda_runtime.h>

__global__ void hardsigmoid_h20_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int total_elements = 4096 * 393216;
    
    float inv6 = 0.16666666666666666f;
    float three = 3.0f;
    float zero = 0.0f;
    float one = 1.0f;
    
    for (; idx < total_elements; idx += 128 * 2048) {
        float val = input[idx];
        
        // Calculate (val + 3.0) * inv6
        float sum = val + three;
        float scaled = sum * inv6;
        
        // Clamp to [0, 1]
        float clamped = scaled > zero ? (scaled < one ? scaled : one) : zero;
        
        output[idx] = clamped;
    }
}

extern "C" void hardsigmoid_launcher(float* output, const float* input, int64_t batch_size, int64_t dim, cudaStream_t stream) {
    hardsigmoid_h20_kernel<<<2048, 128, 0, stream>>>(output, input);
}