#include <cuda_runtime.h>

__global__ void fused_batchnorm_relu_kernel(const float* input, const float* weight, const float* bias,
                                             const float* running_mean, const float* running_var,
                                             float eps, float* output, int batch_size, int channels,
                                             int height, int width) {
    int tid = blockIdx.x * 128 + threadIdx.x;
    int total_elements = batch_size * channels * height * width;

    if (tid < total_elements) {
        int channel_idx = (tid / (height * width)) % channels;

        float x = input[tid];
        float w = weight[channel_idx];
        float b_val = bias[channel_idx];
        float m = running_mean[channel_idx];
        float v = running_var[channel_idx];

        float inv_std = rsqrt(v + eps);
        float val = w * (x - m) * inv_std + b_val;
        output[tid] = val > 0 ? val : 0.0f;
    }
}

extern "C" void fused_batchnorm_relu_launcher(const float* input, const float* weight, const float* bias,
                                              const float* running_mean, const float* running_var,
                                              float eps, float* output, int batch_size, int channels,
                                              int height, int width, cudaStream_t stream) {
    int blocks = (batch_size * channels * height * width + 128 - 1) / 128;
    fused_batchnorm_relu_kernel<<<blocks, 128, 0, stream>>>(
        input, weight, bias, running_mean, running_var, eps, output, batch_size, channels, height, width
    );
}
