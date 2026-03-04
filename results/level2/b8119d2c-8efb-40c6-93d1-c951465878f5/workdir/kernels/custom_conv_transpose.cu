#include <cuda_runtime.h>

__global__ void custom_conv_transpose_kernel(
    float* output,
    const float* input,
    const float* weight,
    const float* bias,
    int batch_size) {

    int tid = blockIdx.x * 256 + threadIdx.x;
    int output_size = batch_size * 64 * 258 * 258;

    if (tid < output_size) {
        int b = tid / (64 * 258 * 258);
        int c_out = (tid % (64 * 258 * 258)) / (258 * 258);
        int oh = ((tid % (64 * 258 * 258)) % (258 * 258)) / 258;
        int ow = ((tid % (64 * 258 * 258)) % (258 * 258)) % 258;

        float sum = 0.0f;
        // Convolution over kernel size 3x3
        for (int k = 0; k < 64; k++) {
            for (int i = 0; i < 3; i++) {
                int ih = oh - i;
                if (ih >= 0 && ih < 256) {
                    for (int j = 0; j < 3; j++) {
                        int iw = ow - j;
                        if (iw >= 0 && iw < 256) {
                            sum += input[b * 64 * 256 * 256 + k * 256 * 256 + ih * 256 + iw] * 
                                   weight[k * 64 * 3 * 3 + c_out * 3 * 3 + i * 3 + j];
                        }
                    }
                }
            }
        }

        output[tid] = sum + bias[c_out];
    }
}

extern "C" void custom_conv_transpose_launcher(
    float* output,
    const float* input,
    const float* weight,
    const float* bias,
    cudaStream_t stream) {

    int output_size = 128 * 64 * 258 * 258;
    int blocks = (output_size + 256 - 1) / 256;
    custom_conv_transpose_kernel<<<blocks, 256, 0, stream>>>(
        output, input, weight, bias, 128
    );
}
