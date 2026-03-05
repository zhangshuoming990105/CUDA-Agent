#include <cuda_runtime.h>

__global__ void fused_post_conv_kernel(float* output, const float* conv_out, const float* multiplier) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 16 * 32 * 16 * 32 * 32; // Correct output size
    
    // Check output bounds
    if (idx < output_size) {
        // Output shape: (16, 32, 16, 32, 32) [N, C, D, H, W]
        int n = idx / (32 * 16 * 32 * 32);
        int rem = idx % (32 * 16 * 32 * 32);
        int c = rem / (16 * 32 * 32);
        rem = rem % (16 * 32 * 32);
        int d = rem / (32 * 32);
        rem = rem % (32 * 32);
        int h = rem / 32;
        int w = rem % 32;
        
        // Conv out shape: (16, 32, 32, 64, 64) [N, C, D, H, W]
        int conv_d = d * 2; // since max pool kernel size is 2
        int conv_h = h * 2;
        int conv_w = w * 2;
        
        float max_val = -INFINITY;
        
        // Max pool over 2x2 kernel for H and W, but D is reduced by half too
        // Wait, MaxPool3d with kernel_size=2 will pool all 3 dimensions: D, H, W
        // So for each output element, we need to consider 2x2x2 = 8 elements from conv_out
        
        for (int kd = 0; kd < 2; kd++) {
            int curr_d = conv_d + kd;
            // Check if curr_d is within conv_out's D bounds (32)
            if (curr_d >= 0 && curr_d < 32) {
                for (int kh = 0; kh < 2; kh++) {
                    int curr_h = conv_h + kh;
                    if (curr_h >= 0 && curr_h < 64) {
                        for (int kw = 0; kw < 2; kw++) {
                            int curr_w = conv_w + kw;
                            if (curr_w >= 0 && curr_w < 64) {
                                int conv_idx = n * 32 * 32 * 64 * 64 + 
                                              c * 32 * 64 * 64 + 
                                              curr_d * 64 * 64 + 
                                              curr_h * 64 + 
                                              curr_w;
                                
                                float val = conv_out[conv_idx];
                                
                                // Apply leaky relu
                                val = val > 0 ? val : 0.2 * val;
                                
                                // Apply multiplier (shape: (32, 1, 1, 1))
                                val *= multiplier[c * 1 * 1 * 1];
                                
                                // Apply leaky relu again
                                val = val > 0 ? val : 0.2 * val;
                                
                                // Update max val
                                if (val > max_val) {
                                    max_val = val;
                                }
                            }
                        }
                    }
                }
            }
        }
        
        output[idx] = max_val;
    }
}

extern "C" void fused_post_conv_launcher(float* output, const float* conv_out, const float* multiplier, cudaStream_t stream) {
    int blocks = (16 * 32 * 16 * 32 * 32 + 128 - 1) / 128;
    fused_post_conv_kernel<<<blocks, 128, 0, stream>>>(output, conv_out, multiplier);
}