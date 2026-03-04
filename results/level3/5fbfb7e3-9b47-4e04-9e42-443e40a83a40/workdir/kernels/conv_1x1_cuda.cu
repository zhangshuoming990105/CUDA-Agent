
#include <cuda_runtime.h>

__global__ void conv_1x1_kernel(const float* input, const float* weight, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_size = 128 * 64 * 256 * 256;

    if (idx < output_size) {
        int batch = idx / (64 * 256 * 256);
        int out_channel = (idx % (64 * 256 * 256)) / (256 * 256);
        int y = (idx % (256 * 256)) / 256;
        int x = idx % 256;

        float sum = 0.0f;
        for (int in_channel = 0; in_channel < 32; in_channel++) {
            float in_val = input[(batch * 32 + in_channel) * 256 * 256 + y * 256 + x];
            float w_val = weight[(out_channel * 32 + in_channel) * 1 * 1 + 0 * 1 + 0];
            sum += in_val * w_val;
        }

        output[idx] = sum;
    }
}

extern "C" void conv_1x1_launcher(const float* input, const float* weight, float* output, cudaStream_t stream) {
    int block_size = 256;
    int output_size = 128 * 64 * 256 * 256;
    int num_blocks = (output_size + block_size - 1) / block_size;

    conv_1x1_kernel<<<num_blocks, block_size, 0, stream>>>(input, weight, output);
}
