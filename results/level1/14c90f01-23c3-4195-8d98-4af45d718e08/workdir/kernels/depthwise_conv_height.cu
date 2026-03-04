
#include <cuda_runtime.h>

__global__ void depthwise_conv_height_kernel(
    const float* input,
    const float* weight,
    float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int batch_size = 64;
    int channels = 8;
    int height = 512;
    int width = 512;

    int output_height = height - 2; // since kernel_size=3, stride=1, padding=0

    if (idx < batch_size * channels * output_height * width) {
        int n = idx / (channels * output_height * width);
        int c = (idx % (channels * output_height * width)) / (output_height * width);
        int oh = ((idx % (channels * output_height * width)) % (output_height * width)) / width;
        int w = ((idx % (channels * output_height * width)) % (output_height * width)) % width;

        float sum = 0.0f;
        for (int k = 0; k < 3; k++) {
            int ih = oh + k; // since padding=0, stride=1, dilation=1
            if (ih >= 0 && ih < height) {
                int input_idx = n * channels * height * width + c * height * width + ih * width + w;
                sum += input[input_idx] * weight[c * 3 + k]; // kernel is (3, 1), so stored as c*3 + h
            }
        }
        output[idx] = sum;
    }
}

extern "C" void depthwise_conv_height_launcher(const float* input, const float* weight, float* output, cudaStream_t stream) {
    int blocks = (64 * 8 * 510 * 512 + 127) / 128;
    depthwise_conv_height_kernel<<<blocks, 128, 0, stream>>>(input, weight, output);
}
