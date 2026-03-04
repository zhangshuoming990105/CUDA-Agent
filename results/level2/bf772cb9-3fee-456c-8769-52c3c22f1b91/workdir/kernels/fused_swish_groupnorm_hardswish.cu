#include <cuda_runtime.h>

__global__ void fused_swish_groupnorm_hardswish_kernel(const float* x, const float* gamma, const float* beta,
                                                      float* output, float* mean, float* var, int batch_size) {
    __shared__ float sum_val[128];
    __shared__ float sq_sum_val[128];

    int idx = blockIdx.x;
    int group_idx = idx / batch_size;
    int batch = idx % batch_size;

    int channels_per_group = 16 / 4;  // Fixed for this problem
    int base_channel = group_idx * channels_per_group;

    sum_val[threadIdx.x] = 0.0f;
    sq_sum_val[threadIdx.x] = 0.0f;
    __syncthreads();

    int elements_per_group = channels_per_group * 31 * 63 * 63;

    // Step 1: Calculate sum and squared sum with swish activation
    for (int i = threadIdx.x; i < elements_per_group; i += 128) {
        int c = base_channel + (i / (31 * 63 * 63));
        int spatial_idx = i % (31 * 63 * 63);

        int linear_idx = batch * (16 * 31 * 63 * 63) +
                         c * (31 * 63 * 63) +
                         spatial_idx;

        float val = x[linear_idx];
        float swished_val = val * (1.0f / (1.0f + exp(-val)));
        sum_val[threadIdx.x] += swished_val;
        sq_sum_val[threadIdx.x] += swished_val * swished_val;
    }

    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum_val[threadIdx.x] += sum_val[threadIdx.x + s];
            sq_sum_val[threadIdx.x] += sq_sum_val[threadIdx.x + s];
        }
        __syncthreads();
    }

    __syncthreads();

    float inv_count = 1.0f / static_cast<float>(elements_per_group);
    float m = sum_val[0] * inv_count;
    float v = sq_sum_val[0] * inv_count - m * m;
    float inv_std = rsqrt(v + 1e-5);

    __syncthreads();

    // Step 2: Normalize, apply hardswish, and write output
    for (int i = threadIdx.x; i < elements_per_group; i += 128) {
        int c = base_channel + (i / (31 * 63 * 63));
        int spatial_idx = i % (31 * 63 * 63);

        int linear_idx = batch * (16 * 31 * 63 * 63) +
                         c * (31 * 63 * 63) +
                         spatial_idx;

        float val = x[linear_idx];
        float swished_val = val * (1.0f / (1.0f + exp(-val)));

        float gamma_val = gamma[c];
        float beta_val = beta[c];

        // Group norm
        float normalized_val = gamma_val * (swished_val - m) * inv_std + beta_val;

        // Hardswish activation
        float hardswish_val = min(max(normalized_val + 3.0f, 0.0f), 6.0f) * normalized_val / 6.0f;

        output[linear_idx] = hardswish_val;
    }
}

extern "C" void fused_swish_groupnorm_hardswish_launcher(const float* x, const float* gamma, const float* beta,
                                                        float* output, float* mean, float* var) {
    int blocks = 4 * 128; // 4 groups * 128 batches
    fused_swish_groupnorm_hardswish_kernel<<<blocks, 128>>>(x, gamma, beta, output, mean, var, 128);
}
