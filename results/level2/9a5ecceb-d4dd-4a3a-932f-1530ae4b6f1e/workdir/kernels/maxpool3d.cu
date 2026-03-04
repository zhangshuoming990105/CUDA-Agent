#include <cuda_runtime.h>

__global__ void maxpool3d_kernel(float* output, const float* input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Input shape after first pool: (128, 16, 7, 15, 15)
    // Output shape after second pool: (128, 16, 3, 7, 7) [since 7/2=3 (floor), 15/2=7 (floor)]
    int output_batch = 128;
    int output_channels = 16;
    int output_depth = 3;
    int output_height = 7;
    int output_width = 7;
    
    int total_elements = output_batch * output_channels * output_depth * output_height * output_width;
    
    if (idx < total_elements) {
        int b = idx / (output_channels * output_depth * output_height * output_width);
        int c = (idx % (output_channels * output_depth * output_height * output_width)) / (output_depth * output_height * output_width);
        int d = ((idx % (output_channels * output_depth * output_height * output_width)) % (output_depth * output_height * output_width)) / (output_height * output_width);
        int h = (((idx % (output_channels * output_depth * output_height * output_width)) % (output_depth * output_height * output_width)) % (output_height * output_width)) / output_width;
        int w = (((idx % (output_channels * output_depth * output_height * output_width)) % (output_depth * output_height * output_width)) % (output_height * output_width)) % output_width;
        
        float max_val = -INFINITY;
        for (int kd = 0; kd < 2; kd++) {
            int input_d = d * 2 + kd;
            if (input_d < 7) {
                for (int kh = 0; kh < 2; kh++) {
                    int input_h = h * 2 + kh;
                    if (input_h < 15) {
                        for (int kw = 0; kw < 2; kw++) {
                            int input_w = w * 2 + kw;
                            if (input_w < 15) {
                                int input_idx = b * 16 * 7 * 15 * 15 + c * 7 * 15 * 15 + input_d * 15 * 15 + input_h * 15 + input_w;
                                float val = input[input_idx];
                                max_val = max(max_val, val);
                            }
                        }
                    }
                }
            }
        }
        
        output[idx] = max_val;
    }
}

extern "C" void maxpool3d_launcher(float* output, const float* input, cudaStream_t stream) {
    int output_batch = 128;
    int output_channels = 16;
    int output_depth = 3;
    int output_height = 7;
    int output_width = 7;
    
    int total_elements = output_batch * output_channels * output_depth * output_height * output_width;
    int blocks = (total_elements + 255) / 256;
    
    maxpool3d_kernel<<<blocks, 256, 0, stream>>>(output, input);
}