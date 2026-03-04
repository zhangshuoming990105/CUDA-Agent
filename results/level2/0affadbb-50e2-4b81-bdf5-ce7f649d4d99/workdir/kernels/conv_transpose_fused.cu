#include <cuda_runtime.h>

__global__ void fused_post_conv_kernel(float* output, const float* conv_out, const float* conv_bias, const float* extra_bias) {
    const int block_size = 256;
    int idx = blockIdx.x * block_size + threadIdx.x;
    int total_elements = 16 * 64 * 32 * 64 * 64;
    
    // Use float4 to load/store 4 elements at once
    float4* out_f4 = reinterpret_cast<float4*>(output);
    const float4* in_f4 = reinterpret_cast<const float4*>(conv_out);
    int total_f4 = total_elements / 4;
    
    // Process multiple elements per thread
    for (int i = idx; i < total_f4; i += gridDim.x * block_size) {
        float4 x = in_f4[i];
        
        // Calculate channel for the first element in the float4
        // All 4 elements should have the same channel
        int base_channel = (i * 4 / (32 * 64 * 64)) % 64;
        
        // Load biases once per channel
        float cb = conv_bias[base_channel];
        float eb = extra_bias[base_channel];
        
        // Process each element using registers for intermediate calculations
        float x0 = x.x + cb;
        float x1 = x.y + cb;
        float x2 = x.z + cb;
        float x3 = x.w + cb;
        
        float ox0 = x0;
        float ox1 = x1;
        float ox2 = x2;
        float ox3 = x3;
        
        x0 = x0 + eb + ox0;
        x1 = x1 + eb + ox1;
        x2 = x2 + eb + ox2;
        x3 = x3 + eb + ox3;
        
        x0 = x0 * ox0 + ox0;
        x1 = x1 * ox1 + ox1;
        x2 = x2 * ox2 + ox2;
        x3 = x3 * ox3 + ox3;
        
        out_f4[i] = make_float4(x0, x1, x2, x3);
    }
}

extern "C" void fused_post_conv_launcher(float* output, const float* conv_out, const float* conv_bias, const float* extra_bias, cudaStream_t stream) {
    int blocks = 32768; // 32k blocks
    int threads_per_block = 256;
    
    fused_post_conv_kernel<<<blocks, threads_per_block, 0, stream>>>(output, conv_out, conv_bias, extra_bias);
}
