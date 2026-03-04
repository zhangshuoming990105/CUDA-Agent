#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_matrix_mult_kernel(float* output, const float* x, const float* weight, const float* bias, const float constant) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int batch_size = 128;
    int features = 16384;

    if (idx < batch_size * features) {
        int i = idx / features;  // batch index
        int j = idx % features;  // output feature index

        float sum = 0.0f;
        for (int k = 0; k < features; k++) {
            sum += x[i * features + k] * weight[j * features + k];
        }
        sum += bias[j];
        output[idx] = min(sum, constant) - constant;
    }
}

extern "C" void fused_matrix_mult_launcher(float* output, const float* x, const float* weight, const float* bias, const float constant, cudaStream_t stream) {
    int blocks = (128 * 16384 + 127) / 128;
    fused_matrix_mult_kernel<<<blocks, 128, 0, stream>>>(output, x, weight, bias, constant);
}
