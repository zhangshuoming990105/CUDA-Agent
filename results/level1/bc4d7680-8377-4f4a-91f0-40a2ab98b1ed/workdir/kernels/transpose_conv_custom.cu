
#include <cuda_runtime.h>

__global__ void optimized_transpose_conv_kernel(
    const float* input,
    const float* weight,
    float* output) {

    int block_idx = blockIdx.x;
    int thread_idx = threadIdx.x;

    // Each block processes one batch element and one output channel (8*24=192 blocks)
    int n = block_idx / 24;  // batch index 0-7
    int c_out = block_idx % 24;  // output channel 0-23

    float sum = 0.0f;

    // Each thread processes one output voxel for this (n, c_out) pair
    int output_voxels = 98 * 98 * 98;  // For each (n, c_out)
    for (int idx = thread_idx; idx < output_voxels; idx += 128) {
        int d_out = idx / (98 * 98);  // output depth 0-97
        int h_out = (idx % (98 * 98)) / 98;  // output height 0-97
        int w_out = idx % 98;  // output width 0-97

        float val = 0.0f;

        // Convolution kernel size is 3x3x3
        for (int k = 0; k < 3; k++) {
            int d_in = d_out - k;
            if (d_in >= 0 && d_in < 96) {
                for (int i = 0; i < 3; i++) {
                    int h_in = h_out - i;
                    if (h_in >= 0 && h_in < 96) {
                        for (int j = 0; j < 3; j++) {
                            int w_in = w_out - j;
                            if (w_in >= 0 && w_in < 96) {
                                // Sum over all input channels
                                for (int c_in = 0; c_in < 48; c_in++) {
                                    int input_idx = n * 48 * 96 * 96 * 96 + c_in * 96 * 96 * 96 + d_in * 96 * 96 + h_in * 96 + w_in;
                                    int weight_idx = c_in * 24 * 3 * 3 * 3 + c_out * 3 * 3 * 3 + k * 3 * 3 + i * 3 + j;
                                    val += input[input_idx] * weight[weight_idx];
                                }
                            }
                        }
                    }
                }
            }
        }

        int output_idx = n * 24 * 98 * 98 * 98 + c_out * 98 * 98 * 98 + idx;
        output[output_idx] = val;
    }
}

extern "C" void custom_transpose_conv_launcher(
    const float* input,
    const float* weight,
    float* output,
    cudaStream_t stream) {

    int grid_size = 8 * 24;  // 8 batches * 24 output channels
    int block_size = 128;   // Threads per block

    optimized_transpose_conv_kernel<<<grid_size, block_size, 0, stream>>>(
        input, weight, output
    );
}
