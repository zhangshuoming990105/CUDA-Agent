#include <cuda_runtime.h>

__global__ void optimized_batch_norm_relu6_kernel(float* output, const float* input, 
                                                    const float* weight, const float* bias, 
                                                    const float* running_mean, const float* running_var, 
                                                    float eps, int batch_size, int channels, 
                                                    int height, int width) {
    int idx = blockIdx.x * 64 + threadIdx.x;
    int total_elements = batch_size * channels * height * width;
    int channel_elements = height * width;

    if (idx < total_elements) {
        int c = (idx / channel_elements) % channels;
        
        // Fetch all necessary channel-wise data first
        float gamma = weight[c];
        float beta = bias[c];
        float mean = running_mean[c];
        float var = running_var[c];
        
        float inv_std = rsqrt(var + eps);
        float gamma_inv_std = gamma * inv_std;
        float beta_minus_gamma_inv_std_mean = beta - gamma_inv_std * mean;
        
        float val = input[idx];
        float normalized_val = gamma_inv_std * val + beta_minus_gamma_inv_std_mean;
        output[idx] = min(max(normalized_val, 0.0f), 6.0f);
    }
}

__global__ void optimized_batch_norm_kernel(float* output, const float* input, 
                                              const float* weight, const float* bias, 
                                              const float* running_mean, const float* running_var, 
                                              float eps, int batch_size, int channels, 
                                              int height, int width) {
    int idx = blockIdx.x * 64 + threadIdx.x;
    int total_elements = batch_size * channels * height * width;
    int channel_elements = height * width;

    if (idx < total_elements) {
        int c = (idx / channel_elements) % channels;
        
        // Fetch all necessary channel-wise data first
        float gamma = weight[c];
        float beta = bias[c];
        float mean = running_mean[c];
        float var = running_var[c];
        
        float inv_std = rsqrt(var + eps);
        float gamma_inv_std = gamma * inv_std;
        float beta_minus_gamma_inv_std_mean = beta - gamma_inv_std * mean;
        
        float val = input[idx];
        output[idx] = gamma_inv_std * val + beta_minus_gamma_inv_std_mean;
    }
}

extern "C" void optimized_batch_norm_relu6_launcher(float* output, const float* input, 
                                                   const float* weight, const float* bias, 
                                                   const float* running_mean, const float* running_var, 
                                                   float eps, int batch_size, int channels, 
                                                   int height, int width, cudaStream_t stream) {
    int total_elements = batch_size * channels * height * width;
    int blocks = (total_elements + 64 - 1) / 64;
    
    optimized_batch_norm_relu6_kernel<<<blocks, 64, 0, stream>>>(
        output, input, weight, bias, running_mean, running_var, 
        eps, batch_size, channels, height, width
    );
}

extern "C" void optimized_batch_norm_launcher(float* output, const float* input, 
                                               const float* weight, const float* bias, 
                                               const float* running_mean, const float* running_var, 
                                               float eps, int batch_size, int channels, 
                                               int height, int width, cudaStream_t stream) {
    int total_elements = batch_size * channels * height * width;
    int blocks = (total_elements + 64 - 1) / 64;
    
    optimized_batch_norm_kernel<<<blocks, 64, 0, stream>>>(
        output, input, weight, bias, running_mean, running_var, 
        eps, batch_size, channels, height, width
    );
}
