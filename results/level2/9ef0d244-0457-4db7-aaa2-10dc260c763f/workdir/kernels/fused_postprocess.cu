#include <cuda_runtime.h>

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

__global__ void fused_bias_batchnorm_extrabias_division_swish_kernel(
    float* output,
    const float* gemm_out,
    const float* gemm_bias,
    const float* running_mean,
    const float* running_var,
    const float* bn_weight,
    const float* bn_bias,
    const float* extra_bias,
    float divide_value,
    float eps,
    int batch_size,
    int features
) {
    int tid = blockIdx.x * 128 + threadIdx.x;
    
    if (tid < batch_size * features) {
        int feature_idx = tid % features;
        
        // Get all required values
        float val = gemm_out[tid];
        float gb = gemm_bias[feature_idx];
        float rm = running_mean[feature_idx];
        float rv = running_var[feature_idx];
        float gw = bn_weight[feature_idx];
        float gb_bn = bn_bias[feature_idx];
        float eb = extra_bias[0];
        
        // Compute inv_std once
        float inv_std = rsqrt(rv + eps);
        
        // Fused operations:
        // 1. Scale and shift by batch norm parameters
        // 2. Add GEMM bias and extra bias
        // 3. Divide
        // 4. Apply swish activation
        val = val * gw * inv_std + (gb_bn - rm * gw * inv_std);
        val += gb + eb;
        val /= divide_value;
        float sig = sigmoid(val);
        output[tid] = val * sig;
    }
}

extern "C" void fused_bias_batchnorm_extrabias_division_swish_launcher(
    float* output,
    const float* gemm_out,
    const float* gemm_bias,
    const float* running_mean,
    const float* running_var,
    const float* bn_weight,
    const float* bn_bias,
    const float* extra_bias,
    float divide_value,
    float eps,
    int batch_size,
    int features,
    cudaStream_t stream
) {
    int blocks = (batch_size * features + 127) / 128;
    fused_bias_batchnorm_extrabias_division_swish_kernel<<<blocks, 128, 0, stream>>>(
        output, gemm_out, gemm_bias, running_mean, running_var, bn_weight, bn_bias,
        extra_bias, divide_value, eps, batch_size, features
    );
}
