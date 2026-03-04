#include <cuda_runtime.h>

__global__ void batch_norm_inference_kernel(float* output, const float* input, const float* weight, const float* bias,
                                             const float* running_mean, const float* running_var, float eps,
                                             int batch_size, int channels, int height, int width) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = batch_size * channels * height * width;

    if (idx < total_elements) {
        int channel = (idx / (height * width)) % channels;

        float inv_std = rsqrt(running_var[channel] + eps);
        float gamma = weight[channel];
        float beta = bias[channel];
        float mean = running_mean[channel];

        output[idx] = gamma * (input[idx] - mean) * inv_std + beta;
    }
}

__global__ void batch_norm_training_kernel(float* output, const float* input, const float* weight, const float* bias,
                                             const float* running_mean, const float* running_var, float eps,
                                             int batch_size, int channels, int height, int width) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = batch_size * channels * height * width;

    if (idx < total_elements) {
        int channel = (idx / (height * width)) % channels;

        float inv_std = rsqrt(running_var[channel] + eps);
        float gamma = weight[channel];
        float beta = bias[channel];
        float mean = running_mean[channel];

        output[idx] = gamma * (input[idx] - mean) * inv_std + beta;
    }
}

extern "C" void batch_norm_launcher(float* output, const float* input, const float* weight, const float* bias,
                                    const float* running_mean, const float* running_var, float eps, bool training,
                                    int batch_size, int channels, int height, int width, cudaStream_t stream) {
    int total_elements = batch_size * channels * height * width;
    int blocks = (total_elements + 255) / 256;

    if (training) {
        batch_norm_training_kernel<<<blocks, 256, 0, stream>>>(
            output, input, weight, bias, running_mean, running_var, eps, batch_size, channels, height, width
        );
    } else {
        batch_norm_inference_kernel<<<blocks, 256, 0, stream>>>(
            output, input, weight, bias, running_mean, running_var, eps, batch_size, channels, height, width
        );
    }
}
