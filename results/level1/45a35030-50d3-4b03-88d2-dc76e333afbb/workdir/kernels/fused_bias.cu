#include <cuda_runtime.h>

__global__ void fused_bias_kernel(float* output, const float* bias, int batch_size, int channels, int depth, int height, int width) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int total_elements = batch_size * channels * depth * height * width;

    while (idx < total_elements) {
        int channel = (idx / (depth * height * width)) % channels;
        output[idx] += bias[channel];
        idx += gridDim.x * 128;
    }
}

extern "C" void fused_bias_launcher(float* output, const float* bias, 
                                    int batch_size, int channels, int depth, int height, int width) {
    int blocks = (batch_size * channels * depth * height * width + 128 - 1) / 128;
    fused_bias_kernel<<<blocks, 128>>>(output, bias, batch_size, channels, depth, height, width);
}
