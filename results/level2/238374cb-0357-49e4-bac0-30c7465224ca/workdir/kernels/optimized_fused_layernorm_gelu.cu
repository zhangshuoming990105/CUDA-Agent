#include <cuda_runtime.h>

__device__ __forceinline__ float gelu_activation(float x) {
    const float cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
    return x * cdf;
}

__global__ void optimized_fused_layernorm_gelu_kernel(float* output, const float* input, const float* weight, const float* bias, float eps) {
    const int idx = blockIdx.x;
    const int block_size = 64;
    const int thread_idx = threadIdx.x;

    const int batch_size = 32;
    const int out_channels = 64;
    const int d = 32;
    const int h = 64;

    const int feature = (idx % (out_channels * d * h)) / (d * h);

    float sum = 0.0f;
    for (int i = thread_idx; i < 64; i += block_size) {
        const int linear_idx = (idx / (out_channels * d * h)) * out_channels * d * h * 64 + 
                               feature * d * h * 64 + 
                               ((idx % (d * h)) / h) * h * 64 + 
                               (idx % h) * 64 + 
                               i;
        sum += input[linear_idx];
    }

    __shared__ float sm_sum[64];
    sm_sum[thread_idx] = sum;
    __syncthreads();

    for (int s = 32; s > 0; s >>= 1) {
        if (thread_idx < s) {
            sm_sum[thread_idx] += sm_sum[thread_idx + s];
        }
        __syncthreads();
    }

    float mean = sm_sum[0] / 64.0f;

    float var = 0.0f;
    for (int i = thread_idx; i < 64; i += block_size) {
        const int linear_idx = (idx / (out_channels * d * h)) * out_channels * d * h * 64 + 
                               feature * d * h * 64 + 
                               ((idx % (d * h)) / h) * h * 64 + 
                               (idx % h) * 64 + 
                               i;
        float diff = input[linear_idx] - mean;
        var += diff * diff;
    }

    __shared__ float sm_var[64];
    sm_var[thread_idx] = var;
    __syncthreads();

    for (int s = 32; s > 0; s >>= 1) {
        if (thread_idx < s) {
            sm_var[thread_idx] += sm_var[thread_idx + s];
        }
        __syncthreads();
    }

    var = sm_var[0] / 64.0f;
    float inv_std = rsqrt(var + eps);

    float gamma = weight[feature];
    float beta = bias[feature];

    for (int i = thread_idx; i < 64; i += block_size) {
        const int linear_idx = (idx / (out_channels * d * h)) * out_channels * d * h * 64 + 
                               feature * d * h * 64 + 
                               ((idx % (d * h)) / h) * h * 64 + 
                               (idx % h) * 64 + 
                               i;
        float x = input[linear_idx];
        float normalized = gamma * (x - mean) * inv_std + beta;
        float gelu_val = gelu_activation(normalized);
        output[linear_idx] = gelu_val;
    }
}

extern "C" void optimized_fused_layernorm_gelu_launcher(float* output, const float* input, const float* weight, const float* bias, float eps, cudaStream_t stream) {
    const int blocks = 32 * 64 * 32 * 64;

    optimized_fused_layernorm_gelu_kernel<<<blocks, 64, 0, stream>>>(output, input, weight, bias, eps);
}
