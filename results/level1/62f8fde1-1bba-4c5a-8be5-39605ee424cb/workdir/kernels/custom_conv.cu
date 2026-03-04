
#include <cuda_runtime.h>

__global__ void custom_conv_kernel(float* output, const float* input, const float* weight) {
    int idx = blockIdx.x * 64 + threadIdx.x;
    int total_elements = 8 * 64 * 508 * 496;
    
    while (idx < total_elements) {
        int batch = idx / (64 * 508 * 496);
        int out_channel = (idx % (64 * 508 * 496)) / (508 * 496);
        int out_h = ((idx % (64 * 508 * 496)) % (508 * 496)) / 496;
        int out_w = ((idx % (64 * 508 * 496)) % (508 * 496)) % 496;
        
        float sum = 0.0f;
        
        // Dilation: 2 for height, 3 for width
        int d_h = 2;
        int d_w = 3;
        
        // Kernel size: 5x9
        int k_h = 5;
        int k_w = 9;
        
        // Padding: 2 for height, 4 for width
        int p_h = 2;
        int p_w = 4;
        
        for (int c_in = 0; c_in < 32; c_in++) {
            for (int k_idx_h = 0; k_idx_h < k_h; k_idx_h++) {
                int in_h = out_h - p_h + k_idx_h * d_h;
                if (in_h >= 0 && in_h < 512) {
                    for (int k_idx_w = 0; k_idx_w < k_w; k_idx_w++) {
                        int in_w = out_w - p_w + k_idx_w * d_w;
                        if (in_w >= 0 && in_w < 512) {
                            // Input: NCHW format
                            int in_idx = batch * (32 * 512 * 512) + c_in * (512 * 512) + in_h * 512 + in_w;
                            // Weight: OCHW format
                            int w_idx = out_channel * (32 * 5 * 9) + c_in * (5 * 9) + k_idx_h * 9 + k_idx_w;
                            sum += input[in_idx] * weight[w_idx];
                        }
                    }
                }
            }
        }
        output[idx] = sum;
        
        idx += 64 * gridDim.x;
    }
}

extern "C" void custom_conv_launcher(float* output, const float* input, const float* weight) {
    int blocks = 1024 * 128;  // 131072 blocks
    custom_conv_kernel<<<blocks, 64>>>(output, input, weight);
}
