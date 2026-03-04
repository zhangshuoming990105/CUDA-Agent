
#include <cuda_runtime.h>

__global__ void avg_pool_fused_kernel(const float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_size = 128 * 64 * 128 * 128;

    if (idx < output_size) {
        int n = idx / (64 * 128 * 128);
        int c = (idx % (64 * 128 * 128)) / (128 * 128);
        int oh = (idx % (128 * 128)) / 128;
        int ow = idx % 128;

        int ih0 = oh * 2;
        int ih1 = ih0 + 1;
        int iw0 = ow * 2;
        int iw1 = iw0 + 1;

        float sum = 0.0f;
        
        sum += input[(n * 64 + c) * 256 * 256 + ih0 * 256 + iw0];
        sum += input[(n * 64 + c) * 256 * 256 + ih0 * 256 + iw1];
        sum += input[(n * 64 + c) * 256 * 256 + ih1 * 256 + iw0];
        sum += input[(n * 64 + c) * 256 * 256 + ih1 * 256 + iw1];

        output[idx] = sum / 4.0f;
    }
}

extern "C" void avg_pool_fused_launcher(const float* input, float* output, cudaStream_t stream) {
    int block_size = 256;
    int output_size = 128 * 64 * 128 * 128;
    int num_blocks = (output_size + block_size - 1) / block_size;

    avg_pool_fused_kernel<<<num_blocks, block_size, 0, stream>>>(input, output);
}
