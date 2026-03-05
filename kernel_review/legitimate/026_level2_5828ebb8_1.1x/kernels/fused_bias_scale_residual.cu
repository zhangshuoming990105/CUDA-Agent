
#include <cuda_runtime.h>

__global__ void fused_bias_scale_residual_kernel(
    const float* matmul_out,
    const float* bias,
    float* output,
    int batch_size,
    int out_features) {
    
    int tid = blockIdx.x * 128 + threadIdx.x;
    
    if (tid < batch_size * out_features) {
        float val = matmul_out[tid];
        float b = bias[tid % out_features];
        output[tid] = (val + b) * 1.5f;
    }
}

extern "C" void fused_bias_scale_residual_launcher(
    const float* matmul_out,
    const float* bias,
    float* output,
    int batch_size,
    int out_features,
    cudaStream_t stream) {
    
    int blocks = (batch_size * out_features + 128 - 1) / 128;
    fused_bias_scale_residual_kernel<<<blocks, 128, 0, stream>>>(
        matmul_out, bias, output, batch_size, out_features);
}
