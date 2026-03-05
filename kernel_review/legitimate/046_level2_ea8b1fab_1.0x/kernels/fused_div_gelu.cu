
#include <cuda_runtime.h>

// Gelu activation function
__device__ __forceinline__ float gelu_activation(float x) {
    float cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
    return x * cdf;
}

__global__ void fused_div_gelu_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 64 + threadIdx.x;
    int total_elements = 1024 * 8192;

    while (idx < total_elements) {
        float val = input[idx] / 10.0f;
        output[idx] = gelu_activation(val);
        idx += gridDim.x * 64;
    }
}

extern "C" void fused_div_gelu_launcher(float* output, const float* input, cudaStream_t stream) {
    int blocks = (1024 * 8192 + 64 - 1) / 64;
    fused_div_gelu_kernel<<<blocks, 64, 0, stream>>>(output, input);
}
