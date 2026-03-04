
#include <cuda_runtime.h>

__global__ void fused_batchnorm_relu_kernel(float* output, const float* input,
    const float* weight, const float* bias, const float* running_mean, const float* running_var,
    float eps, int n, int c, int h, int w) {

    int tid = blockIdx.x * 64 + threadIdx.x;
    int total_elements = n * c * h * w;

    if (tid < total_elements) {
        int ch = (tid / (h * w)) % c;
        
        float inv_std = rsqrt(running_var[ch] + eps);
        float gamma = weight[ch];
        float beta = bias[ch];
        float mean = running_mean[ch];

        float val = input[tid];
        float normalized = gamma * (val - mean) * inv_std + beta;
        output[tid] = max(normalized, 0.0f);
    }
}

extern "C" void fused_batchnorm_relu_launcher(float* output, const float* input,
    const float* weight, const float* bias, const float* running_mean, const float* running_var,
    float eps, int n, int c, int h, int w) {

    int grid_size = (n * c * h * w + 64 - 1) / 64;
    fused_batchnorm_relu_kernel<<<grid_size, 64>>>(output, input, weight, bias, running_mean, running_var, eps, n, c, h, w);
}
