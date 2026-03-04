#include <cuda_runtime.h>

__global__ void maxpool3d_first_kernel(float* output, const float* input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Input shape: (128, 16, 14, 30, 30)
    int batch_size = 128;
    int channels = 16;
    int depth = 14;
    int height = 30;
    int width = 30;
    
    // Output shape: (128, 16, 7, 15, 15)
    int output_batch = 128;
    int output_channels = 16;
    int output_depth = 7;
    int output_height = 15;
    int output_width = 15;
    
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
            for (int kh = 0; kh < 2; kh++) {
                int input_h = h * 2 + kh; 
                for (int kw = 0; kw < 2; kw++) {
                    int input_w = w * 2 + kw;
                    
                    float val = input[b * channels * depth * height * width + c * depth * height * width + input_d * height * width + input_h * width + input_w];
                    max_val = max(max_val, val);
                }
            }
        }
        
        output[idx] = max_val;
    }
}

extern "C" void maxpool3d_first_launcher(float* output, const float* input, cudaStream_t stream) {
    int output_batch = 128;
    int output_channels = 16;
    int output_depth = 7;
    int output_height = 15;
    int output_width = 15;
    
    int total_elements = output_batch * output_channels * output_depth * output_height * output_width;
    int blocks = (total_elements + 255) / 256;
    
    maxpool3d_first_kernel<<<blocks, 256, 0, stream>>>(output, input);
}