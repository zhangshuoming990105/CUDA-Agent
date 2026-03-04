#include <cuda_runtime.h>

__global__ void depthwise_conv_5x5_stride_2_kernel(float* output, const float* input, const float* weight) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_size = 10 * 672 * 112 * 112;

    if (idx < output_size) {
        int batch = idx / (672 * 112 * 112);
        int channel = (idx % (672 * 112 * 112)) / (112 * 112);
        int oh = ((idx % (672 * 112 * 112)) % (112 * 112)) / 112;
        int ow = ((idx % (672 * 112 * 112)) % (112 * 112)) % 112;

        int in_h = oh * 2;
        int in_w = ow * 2;
        
        float sum = 0.0f;
        
        // Kernel size 5x5, padding 2
        for (int k = 0; k < 5; k++) {
            int i_h = in_h + k - 2;
            if (i_h >= 0 && i_h < 224) {
                for (int l = 0; l < 5; l++) {
                    int i_w = in_w + l - 2;
                    if (i_w >= 0 && i_w < 224) {
                        int in_idx = batch * 672 * 224 * 224 + channel * 224 * 224 + i_h * 224 + i_w;
                        sum += input[in_idx] * weight[channel * 25 + k * 5 + l];
                    }
                }
            }
        }
        
        output[idx] = sum;
    }
}

extern "C" void depthwise_conv_launcher(float* output, const float* input, const float* weight, cudaStream_t stream) {
    int output_size = 10 * 672 * 112 * 112;
    int blocks = (output_size + 256 - 1) / 256;
    
    depthwise_conv_5x5_stride_2_kernel<<<blocks, 256, 0, stream>>>(output, input, weight);
}
