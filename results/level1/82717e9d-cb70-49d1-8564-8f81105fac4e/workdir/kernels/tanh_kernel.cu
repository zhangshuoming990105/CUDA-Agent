#include <cuda_runtime.h>
#include <cmath>

__global__ void tanh_kernel(float* output, const float* input, int64_t n) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int64_t elements_per_thread = (n + gridDim.x * 128 - 1) / (gridDim.x * 128);

    for (int i = 0; i < elements_per_thread; ++i) {
        int64_t current_idx = idx + i * gridDim.x * 128;
        if (current_idx < n) {
            // Use the __float_as_uint trick to avoid overflow in exp
            float val = input[current_idx];
            
            if (val > 20.0f) {
                output[current_idx] = 1.0f;
            } else if (val < -20.0f) {
                output[current_idx] = -1.0f;
            } else {
                float exp_val = exp(2.0f * val);
                output[current_idx] = (exp_val - 1.0f) / (exp_val + 1.0f);
            }
        }
    }
}

extern "C" void tanh_kernel_launcher(float* output, const float* input, int64_t n, cudaStream_t stream) {
    int grid_size = 1024 * 512;  // 524,288 blocks
    int block_size = 128;
    tanh_kernel<<<grid_size, block_size, 0, stream>>>(output, input, n);
}
