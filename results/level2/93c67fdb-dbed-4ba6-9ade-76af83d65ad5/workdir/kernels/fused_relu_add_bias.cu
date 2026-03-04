#include <cuda_runtime.h>

__global__ void fused_relu_add_bias_kernel(float* output, const float* input, const float* extra_bias) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 128 * 128 * 126 * 126;
    
    // Vectorized reads for better memory throughput
    float* out_f = reinterpret_cast<float*>(output);
    const float* in_f = reinterpret_cast<const float*>(input);
    const float* eb_f = reinterpret_cast<const float*>(extra_bias);
    
    while (idx * 4 < output_size) {
        int base_idx = idx * 4;
        int channel = (base_idx / (126 * 126)) % 128;
        
        float4 val = *reinterpret_cast<const float4*>(in_f + base_idx);
        float bias_val = eb_f[channel];
        
        // Apply ReLU to each element and add bias
        val.x = max(val.x, 0.0f) + bias_val;
        val.y = max(val.y, 0.0f) + bias_val;
        val.z = max(val.z, 0.0f) + bias_val;
        val.w = max(val.w, 0.0f) + bias_val;
        
        *reinterpret_cast<float4*>(out_f + base_idx) = val;
        
        idx += gridDim.x * 128;
    }
}

extern "C" void fused_relu_add_bias_launcher(float* output, const float* input, const float* extra_bias, cudaStream_t stream) {
    int blocks = 2048 * 64; // Tuned for H20
    fused_relu_add_bias_kernel<<<blocks, 128, 0, stream>>>(output, input, extra_bias);
}
