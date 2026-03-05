#include <cuda_runtime.h>

__global__ void fused_post_matmul_kernel(float* output, const float* cublas_out, const float* bias) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int total_elements = 128 * 32768;

    if (idx < total_elements) {
        int out_feature = idx % 32768;
        float val = cublas_out[idx] + bias[out_feature];
        float sig = 1.0f / (1.0f + exp(-val));
        output[idx] = val * sig * 2.0f;
    }
}

extern "C" void fused_post_matmul_launcher(float* output, const float* cublas_out, const float* bias) {
    int total_elements = 128 * 32768;
    int blocks = (total_elements + 127) / 128;

    fused_post_matmul_kernel<<<blocks, 128>>>(output, cublas_out, bias);
}
