
#include <cuda_runtime.h>

__global__ void fused_batchnorm_avgpool_v3_kernel(const float* __restrict__ input,
                                                   const float* __restrict__ weight,
                                                   const float* __restrict__ bias,
                                                   const float* __restrict__ running_mean,
                                                   const float* __restrict__ running_var,
                                                   const float eps,
                                                   float* __restrict__ output) {
    const int block_size = 512;
    const int idx = blockIdx.x * block_size + threadIdx.x;
    const int num_blocks = gridDim.x;

    __shared__ float sm_sum[512];

    float sum = 0.0f;
    const int output_size = 64 * 16 * 15 * 15 * 15;

    // Each thread processes multiple output elements
    for (int i = idx; i < output_size; i += num_blocks * block_size) {
        // Calculate output coordinates
        const int n = i / (16 * 15 * 15 * 15);
        const int rem = i % (16 * 15 * 15 * 15);
        const int c = rem / (15 * 15 * 15);
        const int d2 = (rem % (15 * 15 * 15)) / (15 * 15);
        const int rem3 = rem % (15 * 15);
        const int h2 = rem3 / 15;
        const int w2 = rem3 % 15;

        // Get batch norm parameters
        const float gamma = weight[c];
        const float beta = bias[c];
        const float mean = running_mean[c];
        const float var = running_var[c];
        const float inv_std = rsqrt(var + eps);
        const float scale = gamma * inv_std;
        const float shift = beta - gamma * mean * inv_std;

        float elem_sum = 0.0f;

        // Calculate base indices for the 4x4x4 block
        const int n_base = n * 16 * 63 * 63 * 63 + c * 63 * 63 * 63;
        const int d_base = d2 * 4;
        const int h_base = h2 * 4;
        const int w_base = w2 * 4;

        for (int d_off = 0; d_off < 4; d_off++) {
            int d = d_base + d_off;
            if (d < 63) {
                int d_idx = n_base + d * 63 * 63;
                for (int h_off = 0; h_off < 4; h_off++) {
                    int h = h_base + h_off;
                    if (h < 63) {
                        int h_idx = d_idx + h * 63;
                        for (int w_off = 0; w_off < 4; w_off++) {
                            int w = w_base + w_off;
                            if (w < 63) {
                                elem_sum += input[h_idx + w] * scale + shift;
                            }
                        }
                    }
                }
            }
        }

        output[i] = elem_sum / 64.0f;
    }
}

extern "C" void fused_batchnorm_avgpool_v3_launcher(const float* input,
                                                    const float* weight,
                                                    const float* bias,
                                                    const float* running_mean,
                                                    const float* running_var,
                                                    const float eps,
                                                    float* output,
                                                    cudaStream_t stream) {
    const int block_size = 512;
    const int num_blocks = 2048; // Tuned for NVIDIA H20

    fused_batchnorm_avgpool_v3_kernel<<<num_blocks, block_size, 0, stream>>>(
        input, weight, bias, running_mean, running_var, eps, output
    );
}
