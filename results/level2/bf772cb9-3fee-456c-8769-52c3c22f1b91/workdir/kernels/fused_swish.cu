#include <cuda_runtime.h>

__global__ void fused_swish_kernel(float* output, const float* input, int64_t n) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    while (idx < n) {
        float val = input[idx];
        output[idx] = val * (1.0f / (1.0f + exp(-val)));
        idx += 128 * gridDim.x;
    }
}

extern "C" void fused_swish_launcher(float* output, const float* input, int64_t n, cudaStream_t stream) {
    int blocks = (n + 128 * 1024 - 1) / (128 * 1024); // Use 1024 blocks per SM
    fused_swish_kernel<<<1024 * 78, 128, 0, stream>>>(output, input, n);
}
