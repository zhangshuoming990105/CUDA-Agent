#include <cuda_runtime.h>

extern "C" void fused_postprocess_launcher(float* output, const float* input, int64_t n, int64_t c, int64_t h, int64_t w, cudaStream_t stream);

__global__ void fused_postprocess_kernel(float* output, const float* input, int64_t n, int64_t c, int64_t h, int64_t w) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int total_elements = n * c * h * w;
    
    while (idx < total_elements) {
        float x = input[idx];
        
        // Step 1: Add 0.5
        x += 0.5f;
        
        // Step 2: Minimum with 0.0
        x = fmin(x, 0.0f);
        
        // Step 3: GELU activation
        // Formula: x * Phi(x)
        // Phi is the cumulative distribution function of the standard normal distribution
        float cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
        x *= cdf;
        
        // Step 4: Multiply by 2.0
        x *= 2.0f;
        
        output[idx] = x;
        
        idx += 128 * gridDim.x;
    }
}

extern "C" void fused_postprocess_launcher(float* output, const float* input, int64_t n, int64_t c, int64_t h, int64_t w, cudaStream_t stream) {
    int blocks = (n * c * h * w + 128 - 1) / 128;
    fused_postprocess_kernel<<<blocks, 128, 0, stream>>>(output, input, n, c, h, w);
}