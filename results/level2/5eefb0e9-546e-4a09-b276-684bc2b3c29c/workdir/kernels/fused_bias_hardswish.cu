
#include <cuda_runtime.h>

__device__ __forceinline__ float hardswish_activation(float x) {
    const float relu6_val = min(max(x + 3.0f, 0.0f), 6.0f);
    return x * relu6_val / 6.0f;
}

__global__ void fused_bias_hardswish_kernel(
    float* output,
    const float* input,
    const float* bias) {
    
    int idx = blockIdx.x * 512 + threadIdx.x;
    int total_elements = 1024 * 16 * 13 * 29 * 29;
    
    if (idx < total_elements) {
        int batch = idx / (16 * 13 * 29 * 29);
        int channel = (idx % (16 * 13 * 29 * 29)) / (13 * 29 * 29);
        
        float val = input[idx] + bias[channel];
        output[idx] = hardswish_activation(val);
    }
}

extern "C" void fused_bias_hardswish_launcher(
    float* output,
    const float* input,
    const float* bias) {
    
    int blocks = (1024 * 16 * 13 * 29 * 29 + 512 - 1) / 512;
    fused_bias_hardswish_kernel<<<blocks, 512>>>(output, input, bias);
}
