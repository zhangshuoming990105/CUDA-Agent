#include <cuda_runtime.h>

__global__ void max_pool_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_height = 56;
    int output_width = 56;

    if (idx < 2 * 64 * output_height * output_width) {
        int batch = idx / (64 * output_height * output_width);
        int channel = (idx % (64 * output_height * output_width)) / (output_height * output_width);
        int oh = ((idx % (64 * output_height * output_width)) % (output_height * output_width)) / output_width;
        int ow = ((idx % (64 * output_height * output_width)) % (output_height * output_width)) % output_width;

        int start_h = oh * 2 - 1;
        int start_w = ow * 2 - 1;

        float max_val = -INFINITY;

        for (int k = 0; k < 3; k++) {
            int ih = start_h + k;
            if (ih >= 0 && ih < 112) {
                for (int l = 0; l < 3; l++) {
                    int iw = start_w + l;
                    if (iw >= 0 && iw < 112) {
                        float val = input[(batch * 64 + channel) * 112 * 112 + ih * 112 + iw];
                        max_val = max(max_val, val);
                    }
                }
            }
        }

        output[idx] = max_val;
    }
}

extern "C" void max_pool_launcher(float* output, const float* input, cudaStream_t stream) {
    int blocks = (2 * 64 * 56 * 56 + 255) / 256;

    max_pool_kernel<<<blocks, 256, 0, stream>>>(output, input);
}
