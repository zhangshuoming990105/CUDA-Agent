#include <cuda_runtime.h>

__global__ void fused_hardswish_kernel(float* output, const float* input, int64_t n) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    while (idx < n) {
        float val = input[idx];
        val += 3.0f;
        val = min(max(val, 0.0f), 6.0f);
        output[idx] = val * input[idx] / 6.0f;
        idx += 128 * gridDim.x;
    }
}

extern "C" void fused_hardswish_launcher(float* output, const float* input, int64_t n, cudaStream_t stream) {
    int blocks = (n + 128 * 1024 - 1) / (128 * 1024); // Use 1024 blocks per SM
    fused_hardswish_kernel<<<1024 * 78, 128, 0, stream>>>(output, input, n);
}
