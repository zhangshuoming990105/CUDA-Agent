#include <cuda_runtime.h>

__global__ void relu_kernel(float* output, const float* input, int64_t n, int64_t c, int64_t h, int64_t w) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int total_elements = n * c * h * w;
    
    while (tid < total_elements) {
        float val = input[tid];
        output[tid] = val > 0 ? val : 0.0f;
        tid += 256 * gridDim.x;
    }
}

extern "C" void relu_launcher(float* output, const float* input, int64_t n, int64_t c, int64_t h, int64_t w, cudaStream_t stream) {
    int blocks = (n * c * h * w + 256 - 1) / 256;
    relu_kernel<<<blocks, 256, 0, stream>>>(output, input, n, c, h, w);
}
