#include <cuda_runtime.h>

__global__ void fused_batchnorm_add_relu_kernel(float* output, const float* input, 
                                                 const float* identity,
                                                 const float* weight, const float* bias,
                                                 const float* running_mean, const float* running_var,
                                                 float eps, int n, int c, int h, int w) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int total_elements = n * c * h * w;

    if (tid < total_elements) {
        int channel = (tid % (c * h * w)) / (h * w);
        
        float x = input[tid];
        float y = identity[tid];
        float gamma = weight[channel];
        float beta = bias[channel];
        float mean = running_mean[channel];
        float var = running_var[channel];
        
        float inv_std = rsqrt(var + eps);
        float normalized_val = gamma * (x - mean) * inv_std + beta;
        float sum_val = normalized_val + y;
        float relu_val = max(sum_val, 0.0f);
        
        output[tid] = relu_val;
    }
}

extern "C" void fused_batchnorm_add_relu_launcher(float* output, const float* input,
                                                   const float* identity,
                                                   const float* weight, const float* bias,
                                                   const float* running_mean, const float* running_var,
                                                   float eps, int n, int c, int h, int w,
                                                   cudaStream_t stream) {
    int blocks = (n * c * h * w + 256 - 1) / 256;
    fused_batchnorm_add_relu_kernel<<<blocks, 256, 0, stream>>>(
        output, input, identity, weight, bias, running_mean, running_var, eps, n, c, h, w
    );
}
