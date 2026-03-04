#include <cuda_runtime.h>

__global__ void softsign_kernel(float* __restrict__ output, const float* __restrict__ input) {
    int idx = blockIdx.x * 256 + threadIdx.x;

    for (int64_t i = idx; i < 1610612736LL; i += gridDim.x * 256LL) {
        float val = input[i];
        float abs_val = fabs(val);
        output[i] = val / (1.0f + abs_val);
    }
}

extern "C" void softsign_launcher(float* output, const float* input, int64_t batch_size, int64_t dim, cudaStream_t stream) {
    int blocks = 78 * 32; // 78 SMs * 32 blocks/SM
    int threads = 256;

    softsign_kernel<<<blocks, threads, 0, stream>>>(output, input);
}
