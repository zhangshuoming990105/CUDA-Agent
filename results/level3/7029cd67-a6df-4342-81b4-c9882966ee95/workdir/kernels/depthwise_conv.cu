/*
 * Depthwise convolution kernel for MobileNetV2
 * Input shape: NCHW (10, C, H, W)
 * Weight shape: (C, 1, 3, 3)
 * Stride: 1 or 2
 * Padding: 1
 * Dilation: 1
 */
#include <cuda_runtime.h>

__global__ void depthwise_conv_kernel(float* output, const float* input, const float* weight,
                                      int batch_size, int channels, int height, int width, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_height = (height + 2 * 1 - 3) / stride + 1; // padding=1, kernel=3
    int output_width = (width + 2 * 1 - 3) / stride + 1;
    
    if (idx < batch_size * channels * output_height * output_width) {
        int n = idx / (channels * output_height * output_width);
        int rem = idx % (channels * output_height * output_width);
        int c = rem / (output_height * output_width);
        rem = rem % (output_height * output_width);
        int oh = rem / output_width;
        int ow = rem % output_width;
        
        float sum = 0.0f;
        
        // Kernel is 3x3, padding=1, dilation=1
        for (int kh = 0; kh < 3; kh++) {
            int ih = oh * stride - 1 + kh;
            if (ih >= 0 && ih < height) {
                for (int kw = 0; kw < 3; kw++) {
                    int iw = ow * stride - 1 + kw;
                    if (iw >= 0 && iw < width) {
                        int input_idx = n * channels * height * width + c * height * width + ih * width + iw;
                        sum += input[input_idx] * weight[c * 9 + kh * 3 + kw]; // 3x3=9
                    }
                }
            }
        }
        
        output[idx] = sum;
    }
}

extern "C" void depthwise_conv_launcher(float* output, const float* input, const float* weight,
                                        int batch_size, int channels, int height, int width, int stride,
                                        cudaStream_t stream) {
    int block_size = 256;
    int output_height = (height + 2 * 1 - 3) / stride + 1;
    int output_width = (width + 2 * 1 - 3) / stride + 1;
    int total_elements = batch_size * channels * output_height * output_width;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    depthwise_conv_kernel<<<grid_size, block_size, 0, stream>>>(
        output, input, weight, batch_size, channels, height, width, stride
    );
}