#include <cuda_runtime.h>

__global__ void fused_bias_sigmoid_scaling_residual_kernel(float* output, const float* x, const float* bias) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int total_elements = 1024 * 8192;

    if (tid < total_elements) {
        float val = x[tid] + bias[tid % 8192];
        float sig = 1.0f / (1.0f + exp(-val));
        output[tid] = val + 2.0f * sig;
    }
}

extern "C" void fused_bias_sigmoid_scaling_residual_launcher(
    float* output,
    const float* x,  // This is the matmul result without bias
    const float* bias,
    cudaStream_t stream
) {
    int blocks = (1024 * 8192 + 256 - 1) / 256;
    fused_bias_sigmoid_scaling_residual_kernel<<<blocks, 256, 0, stream>>>(output, x, bias);
}
