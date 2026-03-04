#include <cuda_runtime.h>

__global__ void adaptive_avg_pool_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int batch_size = 2;
    int channels = 512;
    int output_size = 1;

    if (idx < batch_size * channels * output_size * output_size) {
        int b = idx / (channels * output_size * output_size);
        int c = (idx % (channels * output_size * output_size)) / (output_size * output_size);

        float sum = 0.0f;
        int count = 0;

        for (int i = 0; i < 7; i++) {
            for (int j = 0; j < 7; j++) {
                int input_idx = (b * 512 + c) * 7 * 7 + i * 7 + j;
                sum += input[input_idx];
                count++;
            }
        }

        output[idx] = sum / static_cast<float>(count);
    }
}

extern "C" void adaptive_avg_pool_launcher(float* output, const float* input, cudaStream_t stream) {
    int blocks = (2 * 512 * 1 * 1 + 255) / 256;

    adaptive_avg_pool_kernel<<<blocks, 256, 0, stream>>>(output, input);
}
