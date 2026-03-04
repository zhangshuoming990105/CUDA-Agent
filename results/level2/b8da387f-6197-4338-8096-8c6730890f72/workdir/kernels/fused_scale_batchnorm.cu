#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_scale_batchnorm_kernel(
    const float* gemm_out,
    const float* scale,
    const float* bn_weight,
    const float* bn_bias,
    const float* running_mean,
    const float* running_var,
    float eps,
    float* output) {
    
    int idx = blockIdx.x * 128 + threadIdx.x;
    int batch_size = 1024;
    int features = 8192;

    if (idx < batch_size * features) {
        int feature = idx % features;

        float x = gemm_out[idx] * scale[feature];
        float mean = running_mean[feature];
        float var = running_var[feature];
        float gamma = bn_weight[feature];
        float beta = bn_bias[feature];

        float inv_std = rsqrt(var + eps);
        float val = gamma * (x - mean) * inv_std + beta;

        output[idx] = val;
    }
}

extern "C" void fused_scale_batchnorm_launcher(
    const float* gemm_out,
    const float* scale,
    const float* bn_weight,
    const float* bn_bias,
    const float* running_mean,
    const float* running_var,
    float eps,
    float* output,
    cudaStream_t stream) {
    
    int blocks = (1024 * 8192 + 128 - 1) / 128;
    fused_scale_batchnorm_kernel<<<blocks, 128, 0, stream>>>(
        gemm_out, scale, bn_weight, bn_bias, running_mean, running_var, eps, output
    );
}
