#include <cuda_runtime.h>

__global__ void fused_bias_relu_div_kernel(float* output, const float* input, const float* bias) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int stride = gridDim.x * 256;
    float divisor = 2.0f;

    for (int i = tid; i < 1024 * 8192; i += stride) {
        float val = input[i];
        float b = bias[i % 8192];  // Bias has shape (8192,)
        val = val + b;             // Add bias
        val = max(val, 0.0f);      // ReLU
        output[i] = val / divisor; // Division
    }
}

extern "C" void fused_bias_relu_div_launcher(float* output, const float* input, const float* bias, cudaStream_t stream) {
    int blocks = (1024 * 8192 + 256 - 1) / 256;
    fused_bias_relu_div_kernel<<<blocks, 256, 0, stream>>>(output, input, bias);
}
