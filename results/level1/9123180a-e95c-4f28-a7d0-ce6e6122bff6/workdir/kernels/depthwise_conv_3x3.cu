#include <cuda_runtime.h>

__global__ void depthwise_conv_3x3_kernel(float* output, const float* input, const float* weight) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 64 * 128 * 254 * 510;

    while (idx < output_size) {
        int batch = idx / (128 * 254 * 510);
        int channel = (idx % (128 * 254 * 510)) / (254 * 510);
        int oh = ((idx % (128 * 254 * 510)) % (254 * 510)) / 510;
        int ow = ((idx % (128 * 254 * 510)) % (254 * 510)) % 510;

        float sum = 0.0f;

        // Convolve with 3x3 kernel
        for (int k = 0; k < 3; k++) {
            int ih = oh + k;  // since stride is 1 and padding is 0
            if (ih >= 0 && ih < 256) {
                for (int l = 0; l < 3; l++) {
                    int iw = ow + l;  // same as above
                    if (iw >= 0 && iw < 512) {
                        float input_val = input[batch * 128 * 256 * 512 + channel * 256 * 512 + ih * 512 + iw];
                        float weight_val = weight[channel * 3 * 3 + k * 3 + l];
                        sum += input_val * weight_val;
                    }
                }
            }
        }

        output[idx] = sum;
        idx += gridDim.x * 128;
    }
}

extern "C" void depthwise_conv_3x3_kernel_launcher(
    float* output,
    const float* input,
    const float* weight,
    cudaStream_t stream
) {
    int output_size = 64 * 128 * 254 * 510;
    int blocks = (output_size + 128 * 1024 - 1) / (128 * 1024);
    blocks = 1024 * 128; // Tuned for H20 GPU

    depthwise_conv_3x3_kernel<<<blocks, 128, 0, stream>>>(
        output, input, weight
    );
}