#include <cuda_runtime.h>

__global__ void fused_post_conv_kernel(float* output, const float* conv_out, const float* scaling_factor, const float* bias) {
    int tid = blockIdx.x * 128 + threadIdx.x;
    int total_elements = 128 * 16 * 14 * 62 * 62;

    // Use vectorized loads/stores
    float4* out_v = reinterpret_cast<float4*>(output);
    const float4* conv_v = reinterpret_cast<const float4*>(conv_out);
    int total_v = total_elements / 4;

    // Calculate stride for vectorized elements
    int stride_v = 128 * gridDim.x;

    for (int i = tid; i < total_v; i += stride_v) {
        float4 v = conv_v[i];
        
        // Calculate channel for the first element of the vector
        int linear_idx = i * 4;
        int channel = ((linear_idx % (16 * 14 * 62 * 62)) / (14 * 62 * 62));
        
        // Load scaling and bias (broadcast from channel)
        float s = scaling_factor[channel];
        float b_val = bias[channel];
        
        // Fused operations
        float v0 = v.x * s;
        float v1 = v.y * s;
        float v2 = v.z * s;
        float v3 = v.w * s;
        
        v0 = tanh(v0);
        v1 = tanh(v1);
        v2 = tanh(v2);
        v3 = tanh(v3);
        
        v0 *= b_val;
        v1 *= b_val;
        v2 *= b_val;
        v3 *= b_val;
        
        v0 = 1.0f / (1.0f + exp(-v0));
        v1 = 1.0f / (1.0f + exp(-v1));
        v2 = 1.0f / (1.0f + exp(-v2));
        v3 = 1.0f / (1.0f + exp(-v3));
        
        // Write output
        out_v[i] = make_float4(v0, v1, v2, v3);
    }
}

extern "C" void fused_post_conv_launcher(float* output, const float* conv_out, const float* scaling_factor, const float* bias, cudaStream_t stream) {
    int blocks = 1024 * 8; // 8192 blocks for more parallelism
    fused_post_conv_kernel<<<blocks, 128, 0, stream>>>(output, conv_out, scaling_factor, bias);
}
