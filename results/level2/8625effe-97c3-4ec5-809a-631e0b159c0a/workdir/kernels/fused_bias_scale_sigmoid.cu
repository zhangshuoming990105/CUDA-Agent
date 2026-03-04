#include <cuda_runtime.h>

__global__ void fused_bias_scale_sigmoid_kernel(float* output, const float* input, const float* bias, float scaling_factor) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    
    int batch_size = 128;
    int out_channels = 128;
    int out_height = 129;
    int out_width = 129;
    int total_elements = batch_size * out_channels * out_height * out_width;
    
    if (idx < total_elements) {
        int c = (idx % (out_channels * out_height * out_width)) / (out_height * out_width);
        
        float val = input[idx];
        float b = bias[c];
        
        // Bias + scale
        float scaled = (val + b) * scaling_factor;
        
        // Sigmoid
        float sig = 1.0f / (1.0f + exp(-scaled));
        
        output[idx] = sig;
    }
}

extern "C" void fused_bias_scale_sigmoid_launcher(float* output, const float* input, const float* bias, float scaling_factor, cudaStream_t stream) {
    int batch_size = 128;
    int out_channels = 128;
    int out_height = 129;
    int out_width = 129;
    int total_elements = batch_size * out_channels * out_height * out_width;
    
    int blocks = (total_elements + 128 - 1) / 128;
    fused_bias_scale_sigmoid_kernel<<<blocks, 128, 0, stream>>>(output, input, bias, scaling_factor);
}