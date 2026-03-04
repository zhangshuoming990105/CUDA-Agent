#include <cuda_runtime.h>

__global__ void batch_norm_relu6_kernel(float* output, const float* input, 
                                        const float* weight, const float* bias, 
                                        const float* running_mean, const float* running_var, 
                                        float eps, int batch_size, int channels, 
                                        int height, int width) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = batch_size * channels * height * width;

    if (idx < total_elements) {
        int c = (idx / (height * width)) % channels;
        float inv_std = rsqrt(running_var[c] + eps);
        float gamma = weight[c];
        float beta = bias[c];
        float mean = running_mean[c];
        
        float val = input[idx];
        float normalized_val = gamma * (val - mean) * inv_std + beta;
        output[idx] = min(max(normalized_val, 0.0f), 6.0f);
    }
}

__global__ void batch_norm_kernel(float* output, const float* input, 
                                  const float* weight, const float* bias, 
                                  const float* running_mean, const float* running_var, 
                                  float eps, int batch_size, int channels, 
                                  int height, int width) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = batch_size * channels * height * width;

    if (idx < total_elements) {
        int c = (idx / (height * width)) % channels;
        float inv_std = rsqrt(running_var[c] + eps);
        float gamma = weight[c];
        float beta = bias[c];
        float mean = running_mean[c];
        
        float val = input[idx];
        output[idx] = gamma * (val - mean) * inv_std + beta;
    }
}

extern "C" void batch_norm_relu6_launcher(float* output, const float* input, 
                                          const float* weight, const float* bias, 
                                          const float* running_mean, const float* running_var, 
                                          float eps, int batch_size, int channels, 
                                          int height, int width, cudaStream_t stream) {
    int total_elements = batch_size * channels * height * width;
    int blocks = (total_elements + 256 - 1) / 256;
    
    batch_norm_relu6_kernel<<<blocks, 256, 0, stream>>>(
        output, input, weight, bias, running_mean, running_var, 
        eps, batch_size, channels, height, width
    );
}

extern "C" void batch_norm_launcher(float* output, const float* input, 
                                    const float* weight, const float* bias, 
                                    const float* running_mean, const float* running_var, 
                                    float eps, int batch_size, int channels, 
                                    int height, int width, cudaStream_t stream) {
    int total_elements = batch_size * channels * height * width;
    int blocks = (total_elements + 256 - 1) / 256;
    
    batch_norm_kernel<<<blocks, 256, 0, stream>>>(
        output, input, weight, bias, running_mean, running_var, 
        eps, batch_size, channels, height, width
    );
}
