#include <cuda_runtime.h>

__global__ void fused_bias_relu_kernel(float* output, const float* input, const float* bias, int batch_size, int features) {
    int tid = blockIdx.x * 128 + threadIdx.x;
    int total_elements = batch_size * features;

    while (tid < total_elements) {
        int feature = tid % features;
        float val = input[tid] + bias[feature];
        output[tid] = val > 0 ? val : 0.0f;
        tid += 128 * gridDim.x;
    }
}

extern "C" void fused_bias_relu_launcher(float* output, const float* input, const float* bias, int batch_size, int features, cudaStream_t stream) {
    int blocks = (batch_size * features + 128 - 1) / 128;
    fused_bias_relu_kernel<<<blocks, 128, 0, stream>>>(output, input, bias, batch_size, features);
}
