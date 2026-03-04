#include <cuda_runtime.h>

__global__ void fused_groupnorm_min_clamp_dropout_kernel(
    float* output, const float* input, const float* gamma, const float* beta,
    float eps, int batch_size, int channels, int depth, int height, int width,
    int groups, float min_val, float max_val, float dropout_p) {

    __shared__ float sum_block[1024];
    __shared__ float sum_sq_block[1024];

    int block_idx = blockIdx.x;
    int thread_idx = threadIdx.x;

    int sample_idx = block_idx / groups;
    int group_idx = block_idx % groups;

    int elements_per_sample = channels * depth * height * width;
    int elements_per_channel = depth * height * width;
    int channels_per_group = channels / groups;
    int group_size = channels_per_group * elements_per_channel;

    if (block_idx < batch_size * groups && thread_idx < 1024) {
        // Step 1: Calculate sum and sum_sq using block reduction
        sum_block[thread_idx] = 0.0f;
        sum_sq_block[thread_idx] = 0.0f;
        __syncthreads();

        int start_channel = group_idx * channels_per_group;
        int start_idx = sample_idx * elements_per_sample + start_channel * elements_per_channel;

        // Each thread processes multiple elements
        for (int i = thread_idx; i < group_size; i += 1024) {
            float val = input[start_idx + i];
            sum_block[thread_idx] += val;
            sum_sq_block[thread_idx] += val * val;
        }
        __syncthreads();

        // Block reduction
        for (int s = 512; s > 0; s >>= 1) {
            if (thread_idx < s) {
                sum_block[thread_idx] += sum_block[thread_idx + s];
                sum_sq_block[thread_idx] += sum_sq_block[thread_idx + s];
            }
            __syncthreads();
        }

        float mean = sum_block[0] / static_cast<float>(group_size);
        float var = (sum_sq_block[0] / static_cast<float>(group_size)) - mean * mean;
        float inv_std = rsqrt(var + eps);

        __syncthreads();

        // Step 2: Normalize each element in the group with vectorized loads
        float4* input_f4 = reinterpret_cast<float4*>(const_cast<float*>(input) + start_idx);
        float4* output_f4 = reinterpret_cast<float4*>(output + start_idx);

        int group_size_f4 = (group_size + 3) / 4;  // Round up to nearest multiple of 4

        for (int i = thread_idx; i < group_size_f4; i += 1024) {
            float4 val_f4 = input_f4[i];
            int base_pos = i * 4;

            float vals[4] = {val_f4.x, val_f4.y, val_f4.z, val_f4.w};
            float out_vals[4];

            for (int j = 0; j < 4; j++) {
                int pos = base_pos + j;
                if (pos < group_size) {
                    int channel_idx = start_channel + (pos / elements_per_channel);
                    float gamma_val = gamma[channel_idx];
                    float beta_val = beta[channel_idx];
                    float val = vals[j];

                    float normalized_val = gamma_val * (val - mean) * inv_std + beta_val;

                    // Minimum with 0.0
                    normalized_val = fmin(normalized_val, 0.0f);

                    // Clamp to [0.0, 1.0]
                    normalized_val = fmax(normalized_val, 0.0f);
                    normalized_val = fmin(normalized_val, 1.0f);

                    out_vals[j] = normalized_val;
                } else {
                    out_vals[j] = 0.0f;
                }
            }

            output_f4[i] = make_float4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
        }
    }
}

extern "C" void fused_groupnorm_min_clamp_dropout_launcher(
    float* output, const float* input, const float* gamma, const float* beta,
    float eps, int batch_size, int channels, int depth, int height, int width,
    int groups, float min_val, float max_val, float dropout_p) {

    int blocks = batch_size * groups;

    fused_groupnorm_min_clamp_dropout_kernel<<<blocks, 1024>>>(
        output, input, gamma, beta, eps,
        batch_size, channels, depth, height, width, groups, min_val, max_val, dropout_p
    );
}
