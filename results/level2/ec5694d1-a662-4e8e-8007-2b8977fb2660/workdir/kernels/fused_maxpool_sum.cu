#include <cuda_runtime.h>

__global__ void fused_maxpool_sum_kernel(const float* input, float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 16 * 10 * 10 * 10;

    if (idx < output_size) {
        int batch = idx / (10 * 10 * 10);
        int d_out = idx % (10 * 10 * 10) / (10 * 10);
        int h_out = (idx % (10 * 10 * 10) % (10 * 10)) / 10;
        int w_out = idx % 10;

        float max_vals[64];
        for (int c = 0; c < 64; c++) {
            max_vals[c] = -INFINITY;
        }

        int d_base = d_out * 3 * 2;
        int h_base = h_out * 3 * 2;
        int w_base = w_out * 3 * 2;

        int batch_base = batch * 64 * 63 * 63 * 63;
        int feature_size = 63 * 63 * 63;

        // Each thread processes one output element, checking all 6x6x6=216 input locations
        for (int d_off = 0; d_off < 6; d_off++) {
            int d = d_base + d_off;
            if (d >= 63) continue;

            int dhw_d = d * 63 * 63;

            for (int h_off = 0; h_off < 6; h_off++) {
                int h = h_base + h_off;
                if (h >= 63) continue;

                int dhw_dh = dhw_d + h * 63;

                for (int w_off = 0; w_off < 6; w_off++) {
                    int w = w_base + w_off;
                    if (w >= 63) continue;

                    int dhw_dhw = dhw_dh + w;

                    // Load 4 consecutive features at once for better bandwidth
                    for (int c = 0; c < 64; c += 4) {
                        float v0 = input[batch_base + c * feature_size + dhw_dhw];
                        float v1 = input[batch_base + (c + 1) * feature_size + dhw_dhw];
                        float v2 = input[batch_base + (c + 2) * feature_size + dhw_dhw];
                        float v3 = input[batch_base + (c + 3) * feature_size + dhw_dhw];

                        if (v0 > max_vals[c]) max_vals[c] = v0;
                        if (v1 > max_vals[c + 1]) max_vals[c + 1] = v1;
                        if (v2 > max_vals[c + 2]) max_vals[c + 2] = v2;
                        if (v3 > max_vals[c + 3]) max_vals[c + 3] = v3;
                    }
                }
            }
        }

        float sum = 0.0f;
        for (int c = 0; c < 64; c++) {
            sum += max_vals[c];
        }

        output[idx] = sum;
    }
}

extern "C" void fused_maxpool_sum_launcher(const float* input, float* output, cudaStream_t stream) {
    int output_size = 16 * 1 * 10 * 10 * 10;
    int blocks = (output_size + 128 - 1) / 128;
    fused_maxpool_sum_kernel<<<blocks, 128, 0, stream>>>(input, output);
}
