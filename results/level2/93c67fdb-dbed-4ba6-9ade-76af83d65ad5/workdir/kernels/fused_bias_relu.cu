#include <cuda_runtime.h>

__global__ void fused_bias_relu_kernel(float* output, const float* input, const float* bias) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_size = 128 * 128 * 126 * 126;
    int channels = 128;
    
    while (idx < output_size) {
        int channel = (idx / (126 * 126)) % channels; // Get the channel index correctly
        float val = input[idx] + bias[channel]; // bias is (128,)
        output[idx] = max(val, 0.0f);
        idx += gridDim.x * 256;
    }
}

extern "C" void fused_bias_relu_launcher(float* output, const float* input, const float* bias, cudaStream_t stream) {
    int blocks = (128 * 128 * 126 * 126 + 256 - 1) / 256;
    fused_bias_relu_kernel<<<blocks, 256, 0, stream>>>(output, input, bias);
}
