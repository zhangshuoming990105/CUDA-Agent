
#include <cuda_runtime.h>

__global__ void depthwise_conv_3x3_vectorized_kernel(const float* input, const float* weight, float* output,
                                                     int batch_size, int in_channels, int in_h, int in_w,
                                                     int stride, int padding) {
    int idx = blockIdx.x * 64 + threadIdx.x;
    int vec_size = 4;
    
    int out_h = (in_h + 2 * padding - 3) / stride + 1;
    int out_w = (in_w + 2 * padding - 3) / stride + 1;
    int out_size = batch_size * in_channels * out_h * out_w;
    
    if (idx < out_size / vec_size) {
        int base_idx = idx * vec_size;
        float out_vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        
        // Process 4 consecutive output elements
        for (int i = 0; i < 4; i++) {
            int out_idx = base_idx + i;
            if (out_idx < out_size) {
                int n = out_idx / (in_channels * out_h * out_w);
                int c = (out_idx % (in_channels * out_h * out_w)) / (out_h * out_w);
                int oh = (out_idx % (out_h * out_w)) / out_w;
                int ow = out_idx % out_w;
                
                float sum = 0.0f;
                int ih_start = oh * stride - padding;
                int iw_start = ow * stride - padding;
                
                for (int kh = 0; kh < 3; kh++) {
                    int ih = ih_start + kh;
                    if (ih >= 0 && ih < in_h) {
                        int base_input_h = (n * in_channels + c) * in_h * in_w + ih * in_w;
                        for (int kw = 0; kw < 3; kw++) {
                            int iw = iw_start + kw;
                            if (iw >= 0 && iw < in_w) {
                                sum += input[base_input_h + iw] * weight[(c * 1 + 0) * 3 * 3 + kh * 3 + kw];
                            }
                        }
                    }
                }
                out_vals[i] = sum;
            }
        }
        
        // Store 4 consecutive floats
        reinterpret_cast<float4*>(output)[idx] = make_float4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
    }
}

extern "C" void depthwise_conv_3x3_forward_launcher(const float* input, const float* weight, float* output,
                                                   int batch_size, int in_channels, int in_h, int in_w,
                                                   int stride, int padding) {
    int out_h = (in_h + 2 * padding - 3) / stride + 1;
    int out_w = (in_w + 2 * padding - 3) / stride + 1;
    int out_size = batch_size * in_channels * out_h * out_w;
    int blocks = (out_size + 4 * 64 - 1) / (4 * 64);
    
    depthwise_conv_3x3_vectorized_kernel<<<blocks, 64>>>(input, weight, output,
                                                         batch_size, in_channels, in_h, in_w,
                                                         stride, padding);
}
