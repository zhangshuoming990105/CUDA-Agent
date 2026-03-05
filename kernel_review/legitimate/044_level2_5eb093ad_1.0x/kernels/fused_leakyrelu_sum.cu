#include <cuda_runtime.h>

__global__ void fused_leakyrelu_sum_kernel(const float* input, float* output, int64_t n, float negative_slope) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    
    while (idx < n) {
        float val = input[idx];
        val = val > 0.0f ? val * 2.0f : negative_slope * val * 2.0f;
        output[idx] = val;
        idx += 128 * gridDim.x;
    }
}

extern "C" void fused_leakyrelu_sum_launcher(const float* input, float* output, int64_t n, float negative_slope, cudaStream_t stream) {
    int blocks = (n + 128 - 1) / 128;
    fused_leakyrelu_sum_kernel<<<blocks, 128, 0, stream>>>(input, output, n, negative_slope);
}
