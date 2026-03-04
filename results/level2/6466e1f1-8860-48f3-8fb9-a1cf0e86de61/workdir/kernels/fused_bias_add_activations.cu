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

__global__ void fused_bias_add_activations_kernel(float* output, const float* input, const float* bias1, const float* bias2, int batch_size, int features) {
    int tid = blockIdx.x * 128 + threadIdx.x;
    int total_elements = batch_size * features;

    if (tid < total_elements) {
        int row = tid / features;
        int col = tid % features;

        float x = input[tid];
        float b1 = bias1[col];
        float b2 = bias2[col];

        // Add both biases
        x = x + b1 + b2;

        // Apply all activations sequentially
        x = swish(x);
        x = tanh(x);
        x = gelu(x);
        x = hardtanh(x);

        output[tid] = x;
    }
}

extern "C" void fused_bias_add_activations_launcher(float* output, const float* input, const float* bias1, const float* bias2, int batch_size, int features, cudaStream_t stream) {
    int blocks = (batch_size * features + 127) / 128;
    fused_bias_add_activations_kernel<<<blocks, 128, 0, stream>>>(output, input, bias1, bias2, batch_size, features);
}
