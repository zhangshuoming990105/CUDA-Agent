#include <cuda_runtime.h>

__global__ void avg_pool_11x11_kernel(const float* input, float* output) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_size = 16 * 64 * 186 * 186;

    if (idx < output_size) {
        int b = idx / (64 * 186 * 186);
        int rem = idx % (64 * 186 * 186);
        int c = rem / (186 * 186);
        rem = rem % (186 * 186);
        int oh = rem / 186;
        int ow = rem % 186;

        int start_h = oh * 11;
        int start_w = ow * 11;

        float sum = 0.0f;
        int base_input_idx = b * 64 * 2048 * 2048 + c * 2048 * 2048;

        for (int k = 0; k < 11; k++) {
            int row_start = base_input_idx + (start_h + k) * 2048 + start_w;
            
            // Read consecutive elements
            for (int l = 0; l < 11; l++) {
                sum += input[row_start + l];
            }
        }

        output[idx] = sum / 121.0f;
    }
}

// C-interface launcher
extern "C" void avg_pool_11x11_launcher(
    const float* input,
    float* output,
    cudaStream_t stream
) {
    int output_size = 16 * 64 * 186 * 186;
    int blocks = (output_size + 256 - 1) / 256;

    avg_pool_11x11_kernel<<<blocks, 256, 0, stream>>>(input, output);
}