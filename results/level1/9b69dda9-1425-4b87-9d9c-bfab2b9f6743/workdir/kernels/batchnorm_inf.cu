#include <cuda_runtime.h>

__global__ void batchnorm_inf_optimized_kernel(
    const float4* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    float4* __restrict__ output) {

    int idx = blockIdx.x * 128 + threadIdx.x;
    int total_elements = (64 * 64 * 512 * 512) / 4;
    const float eps = 1e-05f;

    for (int i = idx; i < total_elements; i += 128 * gridDim.x) {
        int feature = ((i * 4) / (512 * 512)) % 64;
        
        // Load all required values
        float m = running_mean[feature];
        float v = running_var[feature];
        float g = gamma[feature];
        float b_val = beta[feature];
        
        // Calculate coefficients
        float inv_std = rsqrt(v + eps);
        float gamma_inv_std = g * inv_std;
        float beta_offset = b_val - gamma_inv_std * m;
        
        // Load input
        float4 xv = x[i];
        
        // Calculate outputs
        output[i].x = xv.x * gamma_inv_std + beta_offset;
        output[i].y = xv.y * gamma_inv_std + beta_offset;
        output[i].z = xv.z * gamma_inv_std + beta_offset;
        output[i].w = xv.w * gamma_inv_std + beta_offset;
    }
}

extern "C" void batchnorm_inf_launcher(
    const float* x,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float* output) {

    // Use a large number of blocks to maximize occupancy
    int blocks = 4096 * 16; // 16 blocks per SM
    batchnorm_inf_optimized_kernel<<<blocks, 128>>>(
        reinterpret_cast<const float4*>(x),
        gamma,
        beta,
        running_mean,
        running_var,
        reinterpret_cast<float4*>(output)
    );
}
