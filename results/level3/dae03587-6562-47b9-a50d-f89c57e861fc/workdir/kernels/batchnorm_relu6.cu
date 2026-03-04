#include <cuda_runtime.h>

__global__ void batchnorm_relu6_kernel(float* output, const float* input, const float* weight, const float* bias,
                                        const float* running_mean, const float* running_var, float eps,
                                        int batch_size, int channels, int height, int width) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int num_elements = batch_size * channels * height * width;
    
    if (idx < num_elements) {
        int feature = (idx % (channels * height * width)) / (height * width);
        
        float val = input[idx];
        float mean = running_mean[feature];
        float var = running_var[feature];
        float gamma = weight[feature];
        float beta = bias[feature];
        
        float inv_std = rsqrt(var + eps);
        float normalized_val = gamma * (val - mean) * inv_std + beta;
        output[idx] = max(min(normalized_val, 6.0f), 0.0f);
    }
}

extern "C" void batchnorm_relu6_launcher(float* output, const float* input, const float* weight, const float* bias,
                                           const float* running_mean, const float* running_var, float eps,
                                           int batch_size, int channels, int height, int width,
                                           cudaStream_t stream) {
    int blocks = (batch_size * channels * height * width + 256 - 1) / 256;
    batchnorm_relu6_kernel<<<blocks, 256, 0, stream>>>(output, input, weight, bias, running_mean, running_var, eps,
                                                      batch_size, channels, height, width);
}