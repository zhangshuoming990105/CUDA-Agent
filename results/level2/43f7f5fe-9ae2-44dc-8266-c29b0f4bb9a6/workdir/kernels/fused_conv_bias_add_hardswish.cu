#include <cuda_runtime.h>

__global__ void fused_conv_bias_add_hardswish_kernel(float* output, const float* conv_out_no_bias, 
                                                    const float* conv_bias, const float* add_input) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = 128 * 64 * 32 * 32 * 32;
    int output_channels = 64;

    if (idx < total_elements) {
        float c = conv_out_no_bias[idx];
        
        // Get conv bias - (out_channels,)
        int channel = (idx / (32 * 32 * 32)) % output_channels;
        float b = conv_bias[channel];
        
        float a = add_input[idx];
        
        float y = c + b + a;
        float hs_val = y + 3.0f;
        hs_val = min(max(hs_val, 0.0f), 6.0f);
        output[idx] = y * y * hs_val / 6.0f;
    }
}

extern "C" void fused_conv_bias_add_hardswish_launcher(float* output, const float* conv_out_no_bias, 
                                                      const float* conv_bias, const float* add_input, 
                                                      cudaStream_t stream) {
    int total_elements = 128 * 64 * 32 * 32 * 32;
    int blocks = (total_elements + 256 - 1) / 256;
    
    fused_conv_bias_add_hardswish_kernel<<<blocks, 256, 0, stream>>>(output, conv_out_no_bias, conv_bias, add_input);
}
