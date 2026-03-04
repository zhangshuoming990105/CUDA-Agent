#include <cuda_runtime.h>

__global__ void fused_transpose_bias_scale_pool_bias_kernel(float* output, const float* input, const float* conv_bias, const float* extra_bias, float scale1, float scale2) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 128 * 16 * 15 * 31 * 31;
    
    if (idx < output_size) {
        int b = idx / (16 * 15 * 31 * 31);
        int c = (idx % (16 * 15 * 31 * 31)) / (15 * 31 * 31);
        int d = ((idx % (16 * 15 * 31 * 31)) % (15 * 31 * 31)) / (31 * 31);
        int h = (((idx % (16 * 15 * 31 * 31)) % (15 * 31 * 31)) % (31 * 31)) / 31;
        int w = (((idx % (16 * 15 * 31 * 31)) % (15 * 31 * 31)) % (31 * 31)) % 31;
        
        // Avg pool over 2x2x2 blocks
        float sum = 0.0f;
        int count = 0;
        
        float cb = conv_bias[c];
        
        for (int k = 0; k < 2; k++) {
            int input_d = d * 2 + k;
            if (input_d < 31) {  // 31 is the transposed conv output depth
                for (int i = 0; i < 2; i++) {
                    int input_h = h * 2 + i;
                    if (input_h < 63) {  // 63 is the transposed conv output height
                        for (int j = 0; j < 2; j++) {
                            int input_w = w * 2 + j;
                            if (input_w < 63) {  // 63 is the transposed conv output width
                                int input_idx = b * 16 * 31 * 63 * 63 + c * 31 * 63 * 63 + input_d * 63 * 63 + input_h * 63 + input_w;
                                sum += (input[input_idx] + cb) * scale1;
                                count++;
                            }
                        }
                    }
                }
            }
        }
        
        float avg = sum / static_cast<float>(count);
        float val = (avg + extra_bias[c]) * scale2;
        output[idx] = val;
    }
}

extern "C" void fused_transpose_bias_scale_pool_bias_launcher(float* output, const float* input, const float* conv_bias, const float* extra_bias, float scale1, float scale2, cudaStream_t stream) {
    int output_size = 128 * 16 * 15 * 31 * 31;
    int blocks = (output_size + 128 - 1) / 128;
    
    fused_transpose_bias_scale_pool_bias_kernel<<<blocks, 128, 0, stream>>>(output, input, conv_bias, extra_bias, scale1, scale2);
}
