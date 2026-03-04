
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_postprocess_kernel(const float* x, const float* conv_bias, const float* custom_bias, float scaling_factor, float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int total_elements = 16 * 128 * 128;  // For each batch and hw
    
    while (idx < total_elements) {
        int b = idx / (128 * 128);
        int hw = idx % (128 * 128);
        
        // Step 1: Calculate mean over depth for all channels
        float means[64];
        for (int c = 0; c < 64; c++) {
            float sum = 0.0f;
            for (int d = 0; d < 32; d++) {
                int orig_idx = b * 64 * 32 * 128 * 128 + c * 32 * 128 * 128 + d * 128 * 128 + hw;
                sum += x[orig_idx];
            }
            means[c] = sum / 32.0f + conv_bias[c] + custom_bias[c];
        }
        
        // Step 2: Calculate softmax over channels
        float max_val = means[0];
        for (int c = 1; c < 64; c++) {
            if (means[c] > max_val) max_val = means[c];
        }
        
        float sum_exp = 0.0f;
        for (int c = 0; c < 64; c++) {
            sum_exp += exp(means[c] - max_val);
        }
        
        float inv_sum = 1.0f / sum_exp;
        
        // Step 3: Apply tanh and scaling
        for (int c = 0; c < 64; c++) {
            float softmax_val = exp(means[c] - max_val) * inv_sum;
            output[b * 64 * 1 * 128 * 128 + c * 1 * 128 * 128 + 0 * 128 * 128 + hw] = tanh(softmax_val) * scaling_factor;
        }
        
        idx += gridDim.x * 128;
    }
}

extern "C" void fused_postprocess_optimized_launcher(const float* x, const float* conv_bias, const float* custom_bias, float scaling_factor, float* output, cudaStream_t stream) {
    int blocks = (16 * 128 * 128 + 128 - 1) / 128;
    
    fused_postprocess_kernel<<<blocks, 128, 0, stream>>>(x, conv_bias, custom_bias, scaling_factor, output);
}
