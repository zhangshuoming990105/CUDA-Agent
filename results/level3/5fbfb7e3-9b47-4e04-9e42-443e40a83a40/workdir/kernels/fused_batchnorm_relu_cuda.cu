
#include <cuda_runtime.h>

__global__ void fused_batchnorm_relu_kernel(const float* input, const float* weight, const float* bias, const float* running_mean, const float* running_var, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int input_size = 128 * 32 * 256 * 256;

    const float eps = 1e-05f;

    if (idx < input_size) {
        int c = (idx / (256 * 256)) % 32;

        float val = input[idx];
        float mean = running_mean[c];
        float var = running_var[c];
        float gamma = weight[c];
        float beta = bias[c];

        float inv_std = rsqrt(var + eps);
        float normalized_val = (val - mean) * inv_std * gamma + beta;
        output[idx] = max(normalized_val, 0.0f);
    }
}

extern "C" void fused_batchnorm_relu_launcher(const float* input, const float* weight, const float* bias, const float* running_mean, const float* running_var, float* output, cudaStream_t stream) {
    int block_size = 256;
    int input_size = 128 * 32 * 256 * 256;
    int num_blocks = (input_size + block_size - 1) / block_size;

    fused_batchnorm_relu_kernel<<<num_blocks, block_size, 0, stream>>>(input, weight, bias, running_mean, running_var, output);
}
