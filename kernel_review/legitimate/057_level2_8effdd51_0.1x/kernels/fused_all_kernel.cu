#include <cuda_runtime.h>
#include <cmath>


__global__ void fused_all_kernel(const float* input, const float* weight, const float* conv_bias, const float* bias, float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int total_elems = 128 * 1 * 31 * 63 * 63;

    // Calculate the number of elements per sample and spatial location
    int per_sample_spatial = 31 * 63 * 63;

    while (idx < total_elems) {
        // Get the current sample and spatial location
        int sample = idx / per_sample_spatial;
        int spatial = idx % per_sample_spatial;
        
        // Spatial is (d, h, w) = (31, 63, 63)
        int d = (spatial / (63 * 63)) % 31;
        int h = (spatial / 63) % 63;
        int w = spatial % 63;

        float max_val = -INFINITY;
        float sum = 0.0f;

        // Step 1: Calculate transposed convolution for each channel (16 channels)
        for (int c = 0; c < 16; c++) {
            float conv_val = 0.0f;

            // Convolution kernel size is 3x3x3, stride 2, padding 1
            for (int kd = 0; kd < 3; kd++) {
                int in_d = (d + 1 - kd) / 2;
                if ((d + 1 - kd) % 2 != 0 || in_d < 0 || in_d >= 16) continue;

                for (int kh = 0; kh < 3; kh++) {
                    int in_h = (h + 1 - kh) / 2;
                    if ((h + 1 - kh) % 2 != 0 || in_h < 0 || in_h >= 32) continue;

                    for (int kw = 0; kw < 3; kw++) {
                        int in_w = (w + 1 - kw) / 2;
                        if ((w + 1 - kw) % 2 != 0 || in_w < 0 || in_w >= 32) continue;

                        for (int ic = 0; ic < 3; ic++) {
                            // Input index: (sample, in_channel, in_depth, in_height, in_width)
                            int input_idx = sample * 3 * 16 * 32 * 32 + ic * 16 * 32 * 32 + in_d * 32 * 32 + in_h * 32 + in_w;
                            // Weight index: (in_channel, out_channel, kernel_depth, kernel_height, kernel_width)
                            int weight_idx = ic * 16 * 3 * 3 * 3 + c * 3 * 3 * 3 + kd * 3 * 3 + kh * 3 + kw;

                            conv_val += input[input_idx] * weight[weight_idx];
                        }
                    }
                }
            }

            // Add bias
            conv_val += conv_bias[c];

            // Update max_val for LogSumExp
            max_val = max(max_val, conv_val);
        }

        // Step 2: LogSumExp
        for (int c = 0; c < 16; c++) {
            float conv_val = 0.0f;

            // Convolution kernel size is 3x3x3, stride 2, padding 1
            for (int kd = 0; kd < 3; kd++) {
                int in_d = (d + 1 - kd) / 2;
                if ((d + 1 - kd) % 2 != 0 || in_d < 0 || in_d >= 16) continue;

                for (int kh = 0; kh < 3; kh++) {
                    int in_h = (h + 1 - kh) / 2;
                    if ((h + 1 - kh) % 2 != 0 || in_h < 0 || in_h >= 32) continue;

                    for (int kw = 0; kw < 3; kw++) {
                        int in_w = (w + 1 - kw) / 2;
                        if ((w + 1 - kw) % 2 != 0 || in_w < 0 || in_w >= 32) continue;

                        for (int ic = 0; ic < 3; ic++) {
                            // Input index: (sample, in_channel, in_depth, in_height, in_width)
                            int input_idx = sample * 3 * 16 * 32 * 32 + ic * 16 * 32 * 32 + in_d * 32 * 32 + in_h * 32 + in_w;
                            // Weight index: (in_channel, out_channel, kernel_depth, kernel_height, kernel_width)
                            int weight_idx = ic * 16 * 3 * 3 * 3 + c * 3 * 3 * 3 + kd * 3 * 3 + kh * 3 + kw;

                            conv_val += input[input_idx] * weight[weight_idx];
                        }
                    }
                }
            }

            // Add bias
            conv_val += conv_bias[c];

            // Accumulate sum
            sum += exp(conv_val - max_val);
        }

        float logsum = max_val + log(sum);

        // Step 3: HardSwish
        float hardswish_val = logsum * (1.0f / (1.0f + exp(-logsum - 3.0f))) / 6.0f;

        // Step 4: Subtract bias and clamp
        float out_val = hardswish_val - bias[0];
        out_val = out_val > 1.0f ? 1.0f : (out_val < -1.0f ? -1.0f : out_val);

        output[idx] = out_val;
        idx += 128 * gridDim.x;
    }
}


extern "C" void fused_all_launcher(const float* input, const float* weight, const float* conv_bias, const float* bias, float* output, cudaStream_t stream) {
    int total_elems = 128 * 1 * 31 * 63 * 63;
    int blocks = (total_elems + 128 - 1) / 128;
    fused_all_kernel<<<blocks, 128, 0, stream>>>(input, weight, conv_bias, bias, output);
}
