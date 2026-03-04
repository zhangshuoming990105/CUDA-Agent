#include <cuda_runtime.h>

__global__ void fused_post_process_kernel(float* output, const float* input, const float constant, int batch_size, int out_features) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int total_elements = batch_size * out_features;

    if (tid < total_elements) {
        float val = input[tid];
        output[tid] = min(val, constant) - constant;
    }
}

extern "C" void fused_post_process_launcher(float* output, const float* input, float constant, int batch_size, int out_features, cudaStream_t stream) {
    int blocks = (batch_size * out_features + 255) / 256;
    fused_post_process_kernel<<<blocks, 256, 0, stream>>>(output, input, constant, batch_size, out_features);
}
