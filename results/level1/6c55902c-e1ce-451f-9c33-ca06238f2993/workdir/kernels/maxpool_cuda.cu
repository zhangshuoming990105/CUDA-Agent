#include <cuda_runtime.h>

__global__ void max_pool_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 32 * 64 * 511 * 511;

    if (idx < output_size) {
        int batch = idx / (64 * 511 * 511);
        int channel = (idx % (64 * 511 * 511)) / (511 * 511);
        int oh = (idx % (511 * 511)) / 511;
        int ow = idx % 511;

        // Calculate input region: kernel size 4, stride 1, padding 1, dilation 1
        int start_h = oh - 1;  // since stride=1 and padding=1, the top-left corner is oh*1 - 1
        int start_w = ow - 1;

        float max_val = -INFINITY;
        
        // Iterate over the 4x4 kernel
        for (int k = 0; k < 4; k++) {
            int in_h = start_h + k;
            if (in_h >= 0 && in_h < 512) {
                for (int l = 0; l < 4; l++) {
                    int in_w = start_w + l;
                    if (in_w >= 0 && in_w < 512) {
                        int input_idx = batch * 64 * 512 * 512 + channel * 512 * 512 + in_h * 512 + in_w;
                        float val = input[input_idx];
                        if (val > max_val) {
                            max_val = val;
                        }
                    }
                }
            }
        }
        
        output[idx] = max_val;
    }
}

extern "C" void max_pool_launcher(float* output, const float* input, cudaStream_t stream) {
    int output_size = 32 * 64 * 511 * 511;
    int blocks = (output_size + 127) / 128;

    max_pool_kernel<<<blocks, 128, 0, stream>>>(output, input);
}
