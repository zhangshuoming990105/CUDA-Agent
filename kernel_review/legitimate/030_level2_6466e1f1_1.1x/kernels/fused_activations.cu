#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float swish(float x) {
    return x * (1.0f / (1.0f + exp(-x)));
}

__device__ __forceinline__ float gelu(float x) {
    const float cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
    return x * cdf;
}

__device__ __forceinline__ float hardtanh(float x) {
    if (x < -1.0f) return -1.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

__global__ void fused_activations_kernel(float* output, const float* input, int batch_size, int features) {
    int tid = blockIdx.x * 128 + threadIdx.x;
    int total_elements = batch_size * features;

    if (tid < total_elements) {
        float x = input[tid];

        // Apply all activations sequentially
        x = swish(x);
        x = tanh(x);
        x = gelu(x);
        x = hardtanh(x);

        output[tid] = x;
    }
}

extern "C" void fused_activations_launcher(float* output, const float* input, int batch_size, int features, cudaStream_t stream) {
    int blocks = (batch_size * features + 127) / 128;
    fused_activations_kernel<<<blocks, 128, 0, stream>>>(output, input, batch_size, features);
}
