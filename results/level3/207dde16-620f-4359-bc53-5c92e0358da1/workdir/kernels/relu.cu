#include <cuda_runtime.h>

__global__ void relu_kernel(float* output, const float* input, int64_t num_elements) {
    int idx = blockIdx.x * 256 + threadIdx.x;

    if (idx < num_elements) {
        float val = input[idx];
        output[idx] = val > 0.0f ? val : 0.0f;
    }
}

extern "C" void relu_launcher(float* output, const float* input, int64_t num_elements, cudaStream_t stream) {
    int blocks = (num_elements + 255) / 256;

    relu_kernel<<<blocks, 256, 0, stream>>>(output, input, num_elements);
}
