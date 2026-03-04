
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_maxpool_logsumexp_relu_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = 4 * 1 * 16 * 64 * 64;
    
    while (idx < total_elements) {
        int batch = idx / (1 * 16 * 64 * 64);
        int d_out = (idx % (1 * 16 * 64 * 64)) / (1 * 64 * 64);
        int h_out = ((idx % (1 * 16 * 64 * 64)) % (1 * 64 * 64)) / 64;
        int w_out = ((idx % (1 * 16 * 64 * 64)) % (1 * 64 * 64)) % 64;
        
        // Step 1: Max pooling first (each channel separately)
        float channel_maxes[64];
        
        for (int c = 0; c < 64; c++) {
            float max_val = -INFINITY;
            int d_in = d_out * 2;
            int h_in = h_out * 2;
            int w_in = w_out * 2;
            
            for (int k = 0; k < 2; k++) {
                int d = d_in + k;
                int d_idx = d * 128 * 128;
                for (int i = 0; i < 2; i++) {
                    int h = h_in + i;
                    int h_idx = h * 128;
                    for (int j = 0; j < 2; j++) {
                        int w = w_in + j;
                        int linear_idx = batch * 64 * 32 * 128 * 128 + 
                                        c * 32 * 128 * 128 + 
                                        d_idx + h_idx + w;
                        float val = input[linear_idx];
                        if (val > max_val) {
                            max_val = val;
                        }
                    }
                }
            }
            channel_maxes[c] = max_val;
        }
        
        // Step 2: Log sum exp across channel dim=1
        float max_val = -INFINITY;
        for (int c = 0; c < 64; c++) {
            if (channel_maxes[c] > max_val) {
                max_val = channel_maxes[c];
            }
        }
        
        float sum = 0.0f;
        for (int c = 0; c < 64; c++) {
            sum += exp(channel_maxes[c] - max_val);
        }
        
        float log_sum = log(sum) + max_val;
        output[idx] = max(log_sum, 0.0f);
        
        idx += gridDim.x * 256;
    }
}

extern "C" void fused_maxpool_logsumexp_relu_launcher(float* output, const float* input, cudaStream_t stream) {
    int blocks = 1024 * 4;  // 4096 blocks
    fused_maxpool_logsumexp_relu_kernel<<<blocks, 256, 0, stream>>>(output, input);
}
