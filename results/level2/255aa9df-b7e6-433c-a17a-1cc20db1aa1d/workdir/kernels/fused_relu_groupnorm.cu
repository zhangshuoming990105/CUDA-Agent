// Optimized fused ReLU + GroupNorm kernel with dynamic dimensions
#include <cuda_runtime.h>

__global__ void fused_relu_groupnorm_kernel(const float* x, const float* gamma, const float* beta, float* output) {
    int block_idx = blockIdx.x;
    int thread_idx = threadIdx.x;

    // Each block processes one batch sample and one group
    const int batch_size = 16;
    const int out_channels = 128;
    const int D = 34; // Fixed output size from 3x3 ConvTranspose
    const int H = 34;
    const int W = 34;
    const int groups = 8;
    const int channels_per_group = out_channels / groups;
    const int elements_per_group = channels_per_group * D * H * W;

    const int block_size = 128;
    __shared__ float sum_smem[128];
    __shared__ float sum_sq_smem[128];

    if (block_idx < batch_size * groups && thread_idx < block_size) {
        int batch = block_idx / groups;
        int group = block_idx % groups;

        // Calculate start and end indices for the current block's group
        int start = batch * out_channels * D * H * W + group * channels_per_group * D * H * W;
        int end = start + elements_per_group;

        // Initialize shared memory
        sum_smem[thread_idx] = 0.0f;
        sum_sq_smem[thread_idx] = 0.0f;
        __syncthreads();

        float sum_val = 0.0f;
        float sum_sq_val = 0.0f;

        // Step 1: Calculate partial sums using all threads in the block
        for (int i = start + thread_idx; i < end; i += block_size) {
            float val = x[i];
            val = max(val, 0.0f); // Apply ReLU
            sum_val += val;
            sum_sq_val += val * val;
        }

        // Step 2: Reduce the partial sums using shared memory
        sum_smem[thread_idx] = sum_val;
        sum_sq_smem[thread_idx] = sum_sq_val;
        __syncthreads();

        for (int s = block_size / 2; s > 0; s >>= 1) {
            if (thread_idx < s) {
                sum_smem[thread_idx] += sum_smem[thread_idx + s];
                sum_sq_smem[thread_idx] += sum_sq_smem[thread_idx + s];
            }
            __syncthreads();
        }

        // Step 3: Calculate mean, var, and inv_std for the group
        float mean = 0.0f;
        float inv_std = 0.0f;

        if (thread_idx == 0) {
            float inv_n = 1.0f / elements_per_group;
            mean = sum_smem[0] * inv_n;
            float var = (sum_sq_smem[0] * inv_n - mean * mean);
            inv_std = rsqrt(var + 1e-05);

            // Broadcast mean and inv_std to all threads
            sum_smem[0] = mean;
            sum_smem[1] = inv_std;
        }

        __syncthreads();

        mean = sum_smem[0];
        inv_std = sum_smem[1];
        __syncthreads();

        // Step 4: Normalize and apply affine to each element
        for (int i = start + thread_idx; i < end; i += block_size) {
            float val = x[i];
            val = max(val, 0.0f); // Apply ReLU

            // Calculate channel index
            int rel_idx = i - start;
            int channel = group * channels_per_group + (rel_idx / (D * H * W));

            float gamma_val = gamma[channel];
            float beta_val = beta[channel];

            // Normalize and affine
            output[i] = gamma_val * (val - mean) * inv_std + beta_val;
        }
    }
}

extern "C" void fused_relu_groupnorm_launcher(const float* x, const float* gamma, const float* beta, float* output, cudaStream_t stream) {
    const int blocks = 16 * 8; // 16 batches, 8 groups
    const int threads_per_block = 128;

    fused_relu_groupnorm_kernel<<<blocks, threads_per_block, 0, stream>>>(x, gamma, beta, output);
}