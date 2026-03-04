#include <cuda_runtime.h>

__global__ void transition_avg_pool_kernel(float* output, const float* input, 
                                          int batch_size, int channels, 
                                          int height, int width) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_size = batch_size * channels * (height / 2) * (width / 2);

    while (idx < output_size) {
        int batch = idx / (channels * (height / 2) * (width / 2));
        int c = (idx % (channels * (height / 2) * (width / 2))) / ((height / 2) * (width / 2));
        int oh = ((idx % (channels * (height / 2) * (width / 2))) % ((height / 2) * (width / 2))) / (width / 2);
        int ow = ((idx % (channels * (height / 2) * (width / 2))) % ((height / 2) * (width / 2))) % (width / 2);

        float sum = 0.0f;
        sum += input[batch * channels * height * width + c * height * width + (oh * 2) * width + ow * 2];
        sum += input[batch * channels * height * width + c * height * width + (oh * 2) * width + ow * 2 + 1];
        sum += input[batch * channels * height * width + c * height * width + (oh * 2 + 1) * width + ow * 2];
        sum += input[batch * channels * height * width + c * height * width + (oh * 2 + 1) * width + ow * 2 + 1];

        output[idx] = sum / 4.0f;
        
        idx += 256 * gridDim.x;
    }
}

extern "C" void transition_avg_pool_launcher(float* output, const float* input, 
                                             int batch_size, int channels, 
                                             int height, int width, 
                                             cudaStream_t stream) {
    int blocks = (batch_size * channels * (height / 2) * (width / 2) + 256 - 1) / 256;
    transition_avg_pool_kernel<<<blocks, 256, 0, stream>>>(output, input, batch_size, channels, height, width);
}
