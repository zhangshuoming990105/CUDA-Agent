#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

__global__ void max_pool_post_fused_kernel(float* output, const float* input, const float* subtract_param) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 128 * 16 * 32 * 32;
    
    if (idx < output_size) {
        int n = idx / (16 * 32 * 32);
        int d_out = (idx % (16 * 32 * 32)) / (32 * 32);
        int h_out = ((idx % (16 * 32 * 32)) % (32 * 32)) / 32;
        int w_out = ((idx % (16 * 32 * 32)) % (32 * 32)) % 32;
        
        // Step 1: Max pooling over 2x2x2 block
        float max_pooled[16] = {-INFINITY};
        
        for (int k = 0; k < 2; k++) {
            int d_in = d_out * 2 + k;
            for (int i = 0; i < 2; i++) {
                int h_in = h_out * 2 + i;
                for (int j = 0; j < 2; j++) {
                    int w_in = w_out * 2 + j;
                    
                    for (int c = 0; c < 16; c++) {
                        int input_idx = n * 16 * 32 * 64 * 64 + c * 32 * 64 * 64 + d_in * 64 * 64 + h_in * 64 + w_in;
                        float val = input[input_idx];
                        
                        if (val > max_pooled[c]) {
                            max_pooled[c] = val;
                        }
                    }
                }
            }
        }
        
        // Step 2: Compute softmax across channels
        float max_logit = max_pooled[0];
        for (int c = 1; c < 16; c++) {
            if (max_pooled[c] > max_logit) {
                max_logit = max_pooled[c];
            }
        }
        
        float sum_exp = 0.0f;
        for (int c = 0; c < 16; c++) {
            sum_exp += exp(max_pooled[c] - max_logit);
        }
        
        float inv_sum = exp(-max_logit) / sum_exp;
        
        // Step 3: Subtract, swish, and find max across channels
        float max_swish = -INFINITY;
        for (int c = 0; c < 16; c++) {
            float softmax_val = exp(max_pooled[c] - max_logit) * inv_sum;
            float x_val = softmax_val - subtract_param[c];
            float s = sigmoid(x_val);
            float swish_val = s * x_val;
            
            if (swish_val > max_swish) {
                max_swish = swish_val;
            }
        }
        
        output[idx] = max_swish;
    }
}

extern "C" void max_pool_post_fused_launcher(float* output, const float* input, const float* subtract_param) {
    int blocks = (128 * 16 * 32 * 32 + 128 - 1) / 128;
    max_pool_post_fused_kernel<<<blocks, 128>>>(output, input, subtract_param);
}
