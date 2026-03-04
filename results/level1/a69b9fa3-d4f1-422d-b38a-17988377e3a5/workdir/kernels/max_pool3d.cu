#include <cuda_runtime.h>

__global__ void max_pool3d_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_size = 16 * 32 * 62 * 62 * 62;

    if (idx < output_size) {
        // Calculate output coordinates
        int batch = idx / (32 * 62 * 62 * 62);
        int channel = (idx % (32 * 62 * 62 * 62)) / (62 * 62 * 62);
        int out_d1 = ((idx % (32 * 62 * 62 * 62)) % (62 * 62 * 62)) / (62 * 62);
        int out_d2 = (((idx % (32 * 62 * 62 * 62)) % (62 * 62 * 62)) % (62 * 62)) / 62;
        int out_d3 = (((idx % (32 * 62 * 62 * 62)) % (62 * 62 * 62)) % (62 * 62)) % 62;

        // Calculate input region for max pooling
        float max_val = -INFINITY;
        int kernel_size = 3;
        int dilation = 3;
        int stride = 2;
        int padding = 1;

        for (int k = 0; k < kernel_size; k++) {
            int in_d1 = out_d1 * stride - padding + k * dilation;
            if (in_d1 >= 0 && in_d1 < 128) {
                for (int j = 0; j < kernel_size; j++) {
                    int in_d2 = out_d2 * stride - padding + j * dilation;
                    if (in_d2 >= 0 && in_d2 < 128) {
                        for (int i = 0; i < kernel_size; i++) {
                            int in_d3 = out_d3 * stride - padding + i * dilation;
                            if (in_d3 >= 0 && in_d3 < 128) {
                                int input_idx = batch * 32 * 128 * 128 * 128 +
                                                channel * 128 * 128 * 128 +
                                                in_d1 * 128 * 128 +
                                                in_d2 * 128 +
                                                in_d3;
                                float val = input[input_idx];
                                if (val > max_val) {
                                    max_val = val;
                                }
                            }
                        }
                    }
                }
            }
        }

        output[idx] = max_val;
    }
}

extern "C" void max_pool3d_launcher(float* output, const float* input, cudaStream_t stream) {
    int output_size = 16 * 32 * 62 * 62 * 62;
    int blocks = (output_size + 256 - 1) / 256;
    max_pool3d_kernel<<<blocks, 256, 0, stream>>>(output, input);
}
