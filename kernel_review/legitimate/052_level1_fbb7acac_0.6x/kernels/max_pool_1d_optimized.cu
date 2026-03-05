#include <cuda_runtime.h>

__global__ void max_pool_1d_optimized_kernel(const float* __restrict__ input, float* __restrict__ output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int base_output_size = 64 * 192;

    if (idx < base_output_size * 128) {  // Process 128 output positions per thread block
        int feature_idx = idx / 128;  // feature_idx = batch*192 + feature
        int start_pos = idx % 128;

        for (int pos = start_pos; pos < 65523; pos += 128) {
            int start = pos - 4;
            float max_val = -INFINITY;

            int base_input = feature_idx * 65536;
            
            for (int k = 0; k < 8; k++) {
                int input_pos = start + k * 3;
                if (input_pos >= 0 && input_pos < 65536) {
                    float val = input[base_input + input_pos];
                    if (val > max_val) {
                        max_val = val;
                    }
                }
            }

            output[feature_idx * 65523 + pos] = max_val;
        }
    }
}

extern "C" void max_pool_1d_optimized_launcher(
    const float* input,
    float* output,
    cudaStream_t stream
) {
    int base_output_size = 64 * 192;
    int blocks = base_output_size;  // One block per feature_idx

    max_pool_1d_optimized_kernel<<<blocks, 128, 0, stream>>>(
        input, output
    );
}