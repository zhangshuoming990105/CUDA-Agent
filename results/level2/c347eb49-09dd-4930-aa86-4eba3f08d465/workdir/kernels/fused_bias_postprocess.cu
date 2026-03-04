
#include <cuda_runtime.h>

__global__ void fused_bias_postprocess_kernel(float* output, const float* gemm_out, const float* bias, int batch_size, int features) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int total_elements = batch_size * features;

    if (tid < total_elements) {
        int row = tid / features;  // batch index
        int col = tid % features; // feature index
        
        float x = gemm_out[tid] + bias[col];
        
        // Swish activation: x * sigmoid(x)
        float sig = 1.0f / (1.0f + exp(-x));
        float swish_val = x * sig;
        
        // Divide by 2.0
        float div_val = swish_val / 2.0f;
        
        // Clamp between -1.0 and 1.0
        float clamp1_val = fmax(-1.0f, fmin(1.0f, div_val));
        
        // Tanh activation
        float tanh_val = tanh(clamp1_val);
        
        // Clamp between -1.0 and 1.0
        float clamp2_val = fmax(-1.0f, fmin(1.0f, tanh_val));
        
        // Write output
        output[tid] = clamp2_val;
    }
}

extern "C" void fused_bias_postprocess_launcher(
    float* output,
    const float* gemm_out,
    const float* bias,
    int batch_size,
    int features,
    cudaStream_t stream
) {
    int blocks = (batch_size * features + 255) / 256;
    fused_bias_postprocess_kernel<<<blocks, 256, 0, stream>>>(output, gemm_out, bias, batch_size, features);
}
