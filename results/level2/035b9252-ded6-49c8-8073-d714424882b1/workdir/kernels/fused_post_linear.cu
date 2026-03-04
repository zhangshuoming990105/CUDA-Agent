#include <cuda_runtime.h>

__global__ void fused_post_linear_kernel(
    float* output,
    const float* gemm_out,
    const float* bias,
    int batch_size,
    int out_features) {

    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = batch_size * out_features;

    if (idx < total_elements) {
        int row = idx / out_features;
        int col = idx % out_features;

        float val = gemm_out[idx] + bias[col];
        val = (val - 2.0f) * 1.5f;
        output[idx] = max(val, 0.0f);
    }
}

extern "C" void fused_post_linear_launcher(
    float* output,
    const float* gemm_out,
    const float* bias,
    int batch_size,
    int out_features,
    cudaStream_t stream) {

    int blocks = (batch_size * out_features + 256 - 1) / 256;
    fused_post_linear_kernel<<<blocks, 256, 0, stream>>>(
        output, gemm_out, bias, batch_size, out_features
    );
}
