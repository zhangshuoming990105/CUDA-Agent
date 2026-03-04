#include <cuda_runtime.h>

// Fused kernel for tanh, scaling by 2.0, bias addition, and max pooling with kernel size 4
__global__ void fused_tanh_scale_bias_maxpool_kernel(float* output, const float* conv_out, const float* bias) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_size = 128 * 64 * 63 * 63;

    if (idx < output_size) {
        int batch = idx / (64 * 63 * 63);
        int channel = (idx % (64 * 63 * 63)) / (63 * 63);
        int oh = (idx % (63 * 63)) / 63;
        int ow = idx % 63;

        int start_h = oh * 4;
        int start_w = ow * 4;

        float max_val = -INFINITY;

        // Check 4x4 window in conv_out
        for (int kh = 0; kh < 4; kh++) {
            int conv_h = start_h + kh;
            if (conv_h < 254) {  // conv_out has height 254
                for (int kw = 0; kw < 4; kw++) {
                    int conv_w = start_w + kw;
                    if (conv_w < 254) {  // conv_out has width 254
                        int conv_idx = batch * 64 * 254 * 254 + channel * 254 * 254 + conv_h * 254 + conv_w;

                        // Compute tanh(conv_out) * 2.0 + bias[channel]
                        float val = tanh(conv_out[conv_idx]) * 2.0f + bias[channel];

                        // Update max_val
                        if (val > max_val) {
                            max_val = val;
                        }
                    }
                }
            }
        }

        output[idx] = max_val;
    }
}

extern "C" void fused_tanh_scale_bias_maxpool_launcher(float* output, const float* conv_out, const float* bias) {
    int block_size = 256;
    int output_size = 128 * 64 * 63 * 63;
    int grid_size = (output_size + block_size - 1) / block_size;

    fused_tanh_scale_bias_maxpool_kernel<<<grid_size, block_size>>>(output, conv_out, bias);
}