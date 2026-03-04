#include <cuda_runtime.h>

__global__ void fused_post_gemm_kernel(float* output, const float* gemm_out, 
                                        const float* scale, const float* bn_weight, 
                                        const float* bn_bias, const float* running_mean, 
                                        const float* running_var, float eps) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int elements = 16384 * 4096;
    
    if (tid < elements) {
        int batch_idx = tid / 4096;  // 16384 batches
        int feat_idx = tid % 4096;   // 4096 features
        
        float val = gemm_out[tid] * scale[feat_idx];
        
        float mean = running_mean[feat_idx];
        float var = running_var[feat_idx];
        float inv_std = rsqrt(var + eps);  // rsqrt is reciprocal square root
        
        float gamma = bn_weight[feat_idx];
        float beta = bn_bias[feat_idx];
        
        output[tid] = gamma * (val - mean) * inv_std + beta;
    }
}

extern "C" void fused_post_gemm_launcher(float* output, const float* gemm_out, 
                                        const float* scale, const float* bn_weight, 
                                        const float* bn_bias, const float* running_mean, 
                                        const float* running_var, float eps) {
    int blocks = (16384 * 4096 + 256 - 1) / 256;
    fused_post_gemm_kernel<<<blocks, 256>>>(output, gemm_out, scale, bn_weight, 
                                             bn_bias, running_mean, running_var, eps);
}