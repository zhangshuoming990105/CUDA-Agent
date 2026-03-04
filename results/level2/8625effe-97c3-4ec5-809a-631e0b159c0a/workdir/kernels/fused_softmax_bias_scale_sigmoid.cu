#include <cuda_runtime.h>

__global__ void fused_softmax_bias_scale_sigmoid_kernel(float* output, const float* input, const float* bias, float scaling_factor) {
    __shared__ float shared_max[128];
    __shared__ float shared_sum[128];

    int idx = threadIdx.x;

    int block_size = 64; // Process 64 spatial locations per block
    int spatial_idx = blockIdx.x % (129 * 129 / block_size);
    int batch_idx = blockIdx.x / (129 * 129 / block_size);

    __syncthreads();

    // Step 1: Each block processes 'block_size' spatial locations
    for (int s = 0; s < block_size; s++) {
        int current_spatial = spatial_idx * block_size + s;
        
        if (current_spatial >= 129 * 129) continue;
        
        int base_input = batch_idx * 128 * 129 * 129 + current_spatial;

        // Step 2: Load all channels for this (batch, spatial) pair
        shared_max[idx] = -INFINITY;
        __syncthreads();

        if (threadIdx.x < 128) {
            float val = input[base_input + threadIdx.x * 129 * 129];
            shared_max[idx] = val;
        }
        __syncthreads();

        // Step 3: Reduction for max
        for (int red_s = 64; red_s > 0; red_s >>= 1) {
            if (idx < red_s) {
                shared_max[idx] = max(shared_max[idx], shared_max[idx + red_s]);
            }
            __syncthreads();
        }

        // Step 4: Compute exponentials and accumulate sum
        shared_sum[idx] = 0.0f;
        __syncthreads();

        if (threadIdx.x < 128) {
            float max_val = shared_max[0];
            float val = input[base_input + threadIdx.x * 129 * 129];
            float exp_val = exp(val - max_val);
            shared_sum[idx] = exp_val;
        }
        __syncthreads();

        // Step 5: Reduction for sum
        for (int red_s = 64; red_s > 0; red_s >>= 1) {
            if (idx < red_s) {
                shared_sum[idx] = shared_sum[idx] + shared_sum[idx + red_s];
            }
            __syncthreads();
        }

        // Step 6: Compute softmax for each channel
        if (threadIdx.x < 128) {
            float sum_val = shared_sum[0];
            float max_val = shared_max[0];
            float val = input[base_input + threadIdx.x * 129 * 129];
            float exp_val = exp(val - max_val);
            float softmax_val = exp_val / sum_val;

            // Step 7: Add bias, scale, sigmoid
            float b = bias[threadIdx.x];
            float scaled = (softmax_val + b) * scaling_factor;
            float sig = 1.0f / (1.0f + exp(-scaled));

            // Write to output
            output[base_input + threadIdx.x * 129 * 129] = sig;
        }
        __syncthreads();
    }
}

extern "C" void fused_softmax_bias_scale_sigmoid_launcher(float* output, const float* input, const float* bias, float scaling_factor, cudaStream_t stream) {
    int blocks_per_batch = (129 * 129 + 64 - 1) / 64; // 64 spatial locations per block
    int blocks = 128 * blocks_per_batch; // 128 batches
    fused_softmax_bias_scale_sigmoid_kernel<<<blocks, 128, 0, stream>>>(output, input, bias, scaling_factor);
}