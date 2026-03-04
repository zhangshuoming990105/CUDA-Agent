#include <cuda_runtime.h>

__global__ void pointwise_conv_kernel(const float* input, const float* weight, float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 16 * 128 * 512 * 512;

    if (idx < output_size) {
        int batch = idx / (128 * 512 * 512);
        int out_channel = (idx % (128 * 512 * 512)) / (512 * 512);
        int row = ((idx % (128 * 512 * 512)) % (512 * 512)) / 512;
        int col = ((idx % (128 * 512 * 512)) % (512 * 512)) % 512;
        
        float sum = 0.0f;
        
        // Calculate input and output indices
        int output_idx = idx;
        int input_base = batch * 64 * 512 * 512;
        int weight_base = out_channel * 64 * 1 * 1;
        
        // Pointwise convolution with 64 input channels and 128 output channels
        for (int c = 0; c < 64; c++) {
            int input_idx = input_base + c * 512 * 512 + row * 512 + col;
            float w = weight[weight_base + c * 1 * 1];
            sum += input[input_idx] * w;
        }
        
        output[output_idx] = sum;
    }
}

extern "C" void pointwise_conv_launcher(const float* input, const float* weight, float* output) {
    int output_size = 16 * 128 * 512 * 512;
    int blocks = (output_size + 128 - 1) / 128;
    
    pointwise_conv_kernel<<<blocks, 128>>>(input, weight, output);
}
