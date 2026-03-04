
#include <cuda_runtime.h>

__global__ void avg_pool_2x2_kernel(const float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_size = 128 * 64 * 128 * 128; // Fixed for our case

    if (idx < output_size) {
        // Calculate output coordinates
        int n = idx / (64 * 128 * 128);
        int c = (idx % (64 * 128 * 128)) / (128 * 128);
        int oh = (idx % (128 * 128)) / 128;
        int ow = idx % 128;

        // Calculate input coordinates - each output unit corresponds to 2x2 input units
        int ih = oh * 2;
        int iw = ow * 2;

        // Sum the 4 input values
        float sum = 0.0f;
        sum += input[(n * 64 + c) * 256 * 256 + ih * 256 + iw];
        sum += input[(n * 64 + c) * 256 * 256 + ih * 256 + iw + 1];
        sum += input[(n * 64 + c) * 256 * 256 + (ih + 1) * 256 + iw];
        sum += input[(n * 64 + c) * 256 * 256 + (ih + 1) * 256 + iw + 1];

        // Average and assign to output
        output[idx] = sum / 4.0f;
    }
}

extern "C" void avg_pool_2x2_launcher(const float* input, float* output, cudaStream_t stream) {
    int block_size = 256;
    int output_size = 128 * 64 * 128 * 128;
    int num_blocks = (output_size + block_size - 1) / block_size;

    avg_pool_2x2_kernel<<<num_blocks, block_size, 0, stream>>>(input, output);
}
