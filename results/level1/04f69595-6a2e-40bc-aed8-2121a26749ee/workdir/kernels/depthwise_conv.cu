#include <cuda_runtime.h>

__global__ void depthwise_conv_kernel(const float* input, const float* weight, float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    
    int output_h = 128 - 3 + 1; // 128 - 3 + 1 = 126
    int output_w = 256 - 7 + 1; // 256 - 7 + 1 = 250
    int output_size = 32 * 128 * output_h * output_w;
    
    if (idx < output_size) {
        int b = idx / (128 * output_h * output_w);
        int c = (idx % (128 * output_h * output_w)) / (output_h * output_w);
        int oh = ((idx % (128 * output_h * output_w)) % (output_h * output_w)) / output_w;
        int ow = ((idx % (128 * output_h * output_w)) % (output_h * output_w)) % output_w;
        
        float sum = 0.0f;
        for (int kh = 0; kh < 3; kh++) {
            int ih = oh + kh;
            if (ih >= 0 && ih < 128) {
                for (int kw = 0; kw < 7; kw++) {
                    int iw = ow + kw;
                    if (iw >= 0 && iw < 256) {
                        float in_val = input[b * 128 * 128 * 256 + c * 128 * 256 + ih * 256 + iw];
                        float w_val = weight[c * 3 * 7 + kh * 7 + kw];
                        sum += in_val * w_val;
                    }
                }
            }
        }
        
        output[idx] = sum;
    }
}

extern "C" void depthwise_conv_launcher(const float* input, const float* weight, float* output) {
    int output_h = 128 - 3 + 1;
    int output_w = 256 - 7 + 1;
    int output_size = 32 * 128 * output_h * output_w;
    
    int blocks = (output_size + 128 - 1) / 128;
    
    depthwise_conv_kernel<<<blocks, 128>>>(input, weight, output);
}
