#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float mish_func(float x) {
    if (x > 88.0f) {
        return x; // exp(x) overflows
    } else {
        float exp_val = exp(x);
        float log_val = log1pf(exp_val);
        float tanh_val = tanh(log_val);
        return x * tanh_val;
    }
}

__global__ void fused_conv_bias_mish_tanh_kernel(float* output, const float* input, const float* bias) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = 16 * 64 * 30 * 62 * 62;
    int vectorized_elements = total_elements / 4;
    
    // Each thread handles 4 consecutive elements
    if (idx < vectorized_elements) {
        int linear_idx = idx * 4;
        
        // Get 4 consecutive elements from input
        float4 x4 = *reinterpret_cast<float4*>(const_cast<float*>(input) + linear_idx);
        
        // Calculate channel for each element
        int base_channel = (linear_idx / (30 * 62 * 62)) % 64;
        
        // All 4 elements should be in the same channel
        float bx = bias[base_channel];
        
        // Add bias
        float v0 = x4.x + bx;
        float v1 = x4.y + bx;
        float v2 = x4.z + bx;
        float v3 = x4.w + bx;
        
        // Compute mish
        float m0 = mish_func(v0);
        float m1 = mish_func(v1);
        float m2 = mish_func(v2);
        float m3 = mish_func(v3);
        
        // Compute tanh
        float t0 = tanh(m0);
        float t1 = tanh(m1);
        float t2 = tanh(m2);
        float t3 = tanh(m3);
        
        // Write output
        float4 out4 = make_float4(t0, t1, t2, t3);
        *reinterpret_cast<float4*>(output + linear_idx) = out4;
    }
}

extern "C" void fused_conv_bias_mish_tanh_launcher(float* output, const float* input, const float* bias, cudaStream_t stream) {
    int blocks = (16 * 64 * 30 * 62 * 62 / 4 + 256 - 1) / 256;
    fused_conv_bias_mish_tanh_kernel<<<blocks, 256, 0, stream>>>(output, input, bias);
}
