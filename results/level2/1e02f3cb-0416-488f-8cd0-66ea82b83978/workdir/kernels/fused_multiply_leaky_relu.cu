#include <cuda_runtime.h>

__global__ void fused_multiply_leaky_relu_kernel(float* output, const float* gemm_out, float multiplier, float negative_slope) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int total_elems = 1024 * 8192;

    if (idx < total_elems) {
        float val = gemm_out[idx] * multiplier;
        output[idx] = val > 0 ? val : negative_slope * val;
    }
}

extern "C" void fused_multiply_leaky_relu_launcher(float* output, const float* gemm_out) {
    float multiplier = 2.0f;
    float negative_slope = 0.1f;

    int blocks = (1024 * 8192 + 128 - 1) / 128;
    fused_multiply_leaky_relu_kernel<<<blocks, 128>>>(output, gemm_out, multiplier, negative_slope);
}