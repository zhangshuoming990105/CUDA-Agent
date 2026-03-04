#include <cuda_runtime.h>

__global__ void custom_transposed_conv_kernel(float* output, const float* input, const float* weight) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    
    int output_size = 8 * 32 * 514 * 1026;
    
    if (idx < output_size) {
        int b = idx / (32 * 514 * 1026);
        int c = (idx % (32 * 514 * 1026)) / (514 * 1026);
        int oh = ((idx % (32 * 514 * 1026)) % (514 * 1026)) / 1026;
        int ow = ((idx % (32 * 514 * 1026)) % (514 * 1026)) % 1026;
        
        float sum = 0.0f;
        
        // For kernel_size=3, stride=1, padding=0
        for (int k = 0; k < 32; k++) {  // in_channels
            for (int i = 0; i < 3; i++) {  // kernel size H
                int ih = oh - i;  // because padding=0 and output_padding=0
                if (ih >= 0 && ih < 512) {
                    for (int j = 0; j < 3; j++) {  // kernel size W
                        int iw = ow - j;  // because padding=0 and output_padding=0
                        if (iw >= 0 && iw < 1024) {
                            sum += input[b * 32 * 512 * 1024 + k * 512 * 1024 + ih * 1024 + iw] * 
                                   weight[k * 32 * 3 * 3 + c * 3 * 3 + i * 3 + j];
                        }
                    }
                }
            }
        }
        
        output[idx] = sum;
    }
}

extern "C" void custom_transposed_conv_launcher(float* output, const float* input, const float* weight, cudaStream_t stream) {
    int output_size = 8 * 32 * 514 * 1026;
    int blocks = (output_size + 256 - 1) / 256;
    
    custom_transposed_conv_kernel<<<blocks, 256, 0, stream>>>(output, input, weight);
}