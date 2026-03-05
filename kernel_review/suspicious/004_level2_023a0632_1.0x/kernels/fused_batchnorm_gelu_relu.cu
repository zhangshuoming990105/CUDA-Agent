#include <cuda_runtime.h>

// Fused kernel for BatchNorm + GELU + ReLU with vectorized loads
__global__ void fused_batchnorm_gelu_relu_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float* output) {
    
    int total_elements = 16384 * 4096 / 4;
    const float eps = 1e-05f;
    const float cdf_coeff = 0.5f;
    const float inv_sqrt_2 = 0.70710678118f;
    
    // Grid-stride loop - each thread processes one float4 at a time
    for (int idx = blockIdx.x * 256 + threadIdx.x; idx < total_elements; idx += gridDim.x * 256) {
        // Load 4 consecutive elements from x
        float4 xv = reinterpret_cast<const float4*>(x)[idx];
        
        // Calculate base feature index for these 4 elements
        int base_feat = (idx * 4) % 4096;
        
        // Load batch norm parameters for the 4 features
        float w0 = weight[base_feat + 0];
        float w1 = weight[base_feat + 1];
        float w2 = weight[base_feat + 2];
        float w3 = weight[base_feat + 3];
        
        float b0 = bias[base_feat + 0];
        float b1 = bias[base_feat + 1]; 
        float b2 = bias[base_feat + 2];
        float b3 = bias[base_feat + 3];
        
        float m0 = running_mean[base_feat + 0];
        float m1 = running_mean[base_feat + 1];
        float m2 = running_mean[base_feat + 2];
        float m3 = running_mean[base_feat + 3];
        
        float v0 = running_var[base_feat + 0];
        float v1 = running_var[base_feat + 1];
        float v2 = running_var[base_feat + 2];
        float v3 = running_var[base_feat + 3];
        
        // Compute inverse standard deviations
        float inv_std0 = rsqrt(v0 + eps);
        float inv_std1 = rsqrt(v1 + eps);
        float inv_std2 = rsqrt(v2 + eps);
        float inv_std3 = rsqrt(v3 + eps);
        
        // Compute batch normalization for each element
        float n0 = w0 * (xv.x - m0) * inv_std0 + b0;
        float n1 = w1 * (xv.y - m1) * inv_std1 + b1;
        float n2 = w2 * (xv.z - m2) * inv_std2 + b2;
        float n3 = w3 * (xv.w - m3) * inv_std3 + b3;
        
        // Compute GELU using erf approximation
        float cdf0 = cdf_coeff * (1.0f + erf(n0 * inv_sqrt_2));
        float cdf1 = cdf_coeff * (1.0f + erf(n1 * inv_sqrt_2));
        float cdf2 = cdf_coeff * (1.0f + erf(n2 * inv_sqrt_2));
        float cdf3 = cdf_coeff * (1.0f + erf(n3 * inv_sqrt_2));
        
        float gelu0 = n0 * cdf0;
        float gelu1 = n1 * cdf1;
        float gelu2 = n2 * cdf2;
        float gelu3 = n3 * cdf3;
        
        // Compute ReLU
        float r0 = max(gelu0, 0.0f);
        float r1 = max(gelu1, 0.0f);
        float r2 = max(gelu2, 0.0f);
        float r3 = max(gelu3, 0.0f);
        
        // Write the 4 elements back to output
        float4 ov = make_float4(r0, r1, r2, r3);
        reinterpret_cast<float4*>(output)[idx] = ov;
    }
}

// C-interface launcher
extern "C" void fused_batchnorm_gelu_relu_launcher(
    const float* x,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float* output,
    cudaStream_t stream) {
    
    int blocks = 1024 * 128;  // 131072 blocks
    int threads = 256;
    
    fused_batchnorm_gelu_relu_kernel<<<blocks, threads, 0, stream>>>(
        x, weight, bias, running_mean, running_var, output
    );
}
