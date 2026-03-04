
#include <cuda_runtime.h>

__global__ void fused_post_conv_kernel(float* output, const float* input, const float* bias_param) {
    int idx = blockIdx.x; // Each block processes one batch element
    int thread_idx = threadIdx.x;
    int block_size = 128;

    __shared__ float sm_sum[128];
    sm_sum[thread_idx] = 0.0f;
    __syncthreads();

    float sum = 0.0f;

    // Step 1: Each thread processes multiple spatial elements across all channels
    for (int i = thread_idx; i < 16 * 7 * 31; i += block_size) {
        int c = i / (7 * 31); // 16 channels
        int d = (i % (7 * 31)) / 31; // 7 depth slices
        int h = (i % (7 * 31)) % 31; // 31 height slices

        // Calculate base indices for this (c, d, h) combination
        int base_input = idx * 16 * 14 * 62 * 62 + c * 14 * 62 * 62 + d * 2 * 62 * 62;
        
        for (int w = 0; w < 31; w++) {
            float max_val = -INFINITY;

            // Max pooling 2x2x2
            for (int k = 0; k < 2; k++) { // depth
                int d_idx = d * 2 + k;
                if (d_idx >= 14) continue;

                int base_d = idx * 16 * 14 * 62 * 62 + c * 14 * 62 * 62 + d_idx * 62 * 62;

                for (int l = 0; l < 2; l++) { // height
                    int h_idx = h * 2 + l;
                    if (h_idx >= 62) continue;

                    int base_h = base_d + h_idx * 62;

                    for (int m = 0; m < 2; m++) { // width
                        int w_idx = w * 2 + m;
                        if (w_idx >= 62) continue;

                        float val = input[base_h + w_idx] / 2.0f;
                        max_val = max(max_val, val);
                    }
                }
            }

            sum += max_val;
        }
    }

    sm_sum[thread_idx] = sum;
    __syncthreads();

    // Step 2: Reduce sum across threads
    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (thread_idx < s) {
            sm_sum[thread_idx] += sm_sum[thread_idx + s];
        }
        __syncthreads();
    }

    if (thread_idx == 0) {
        float avg_val = sm_sum[0] / (16 * 7 * 31 * 31);
        float total_sum = 0.0f;

        // Step 3: Calculate sum over channels with bias
        for (int c = 0; c < 16; c++) {
            float channel_sum = 0.0f;
            
            for (int d = 0; d < 7; d++) {
                for (int h = 0; h < 31; h++) {
                    for (int w = 0; w < 31; w++) {
                        float max_val = -INFINITY;

                        for (int k = 0; k < 2; k++) {
                            int d_idx = d * 2 + k;
                            if (d_idx >= 14) continue;

                            int base_d = idx * 16 * 14 * 62 * 62 + c * 14 * 62 * 62 + d_idx * 62 * 62;

                            for (int l = 0; l < 2; l++) {
                                int h_idx = h * 2 + l;
                                if (h_idx >= 62) continue;

                                int base_h = base_d + h_idx * 62;

                                for (int m = 0; m < 2; m++) {
                                    int w_idx = w * 2 + m;
                                    if (w_idx >= 62) continue;

                                    float val = input[base_h + w_idx] / 2.0f;
                                    max_val = max(max_val, val);
                                }
                            }
                        }

                        channel_sum += max_val;
                    }
                }
            }

            float channel_avg = channel_sum / (7 * 31 * 31);
            total_sum += channel_avg + bias_param[c];
        }

        output[idx * 1 * 1 * 1] = total_sum;
    }
}

extern "C" void fused_post_conv_launcher(float* output, const float* input, const float* bias, cudaStream_t stream) {
    int blocks = 128;
    int threads = 128;
    fused_post_conv_kernel<<<blocks, threads, 0, stream>>>(output, input, bias);
}
