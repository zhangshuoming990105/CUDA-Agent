#include <cuda_runtime.h>

__global__ void expand1x1_conv_relu_kernel(float* output, const float* input, const float* weight, const float* bias) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int total_elements = 128 * 64 * 256 * 256;
    
    while (idx < total_elements) {
        int n = idx / (64 * 256 * 256);
        int c = (idx % (64 * 256 * 256)) / (256 * 256);
        int h = (idx % (256 * 256)) / 256;
        int w = idx % 256;
        
        float sum = 0.0f;
        for (int k = 0; k < 6; k++) {
            sum += input[n * 6 * 256 * 256 + k * 256 * 256 + h * 256 + w] * weight[c * 6 * 1 * 1 + k * 1 * 1 + 0 * 1 + 0];
        }
        sum += bias[c];
        
        output[idx] = sum > 0 ? sum : 0.0f;
        
        idx += gridDim.x * 128;
    }
}

extern "C" void expand1x1_conv_relu_launcher(float* output, const float* input, const float* weight, const float* bias, cudaStream_t stream) {
    int blocks = (128 * 64 * 256 * 256 + 128 - 1) / 128;
    expand1x1_conv_relu_kernel<<<blocks, 128, 0, stream>>>(output, input, weight, bias);
}