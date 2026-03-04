#include <cuda_runtime.h>

__global__ void dense_block_fusion_kernel(float* output, 
                                          const float* x, 
                                          const float* x_new, 
                                          int batch_size, 
                                          int x_channels, 
                                          int new_channels, 
                                          int height, 
                                          int width) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_size = batch_size * (x_channels + new_channels) * height * width;

    while (idx < output_size) {
        int output_channel = (idx / (height * width)) % (x_channels + new_channels);
        int batch = idx / ((x_channels + new_channels) * height * width);
        int hw = idx % (height * width);

        if (output_channel < x_channels) {
            output[idx] = x[batch * x_channels * height * width + output_channel * height * width + hw];
        } else {
            output[idx] = x_new[batch * new_channels * height * width + (output_channel - x_channels) * height * width + hw];
        }
        
        idx += 256 * gridDim.x;
    }
}

extern "C" void dense_block_fusion_launcher(float* output, 
                                             const float* x, 
                                             const float* x_new, 
                                             int batch_size, 
                                             int x_channels, 
                                             int new_channels, 
                                             int height, 
                                             int width, 
                                             cudaStream_t stream) {
    int blocks = (batch_size * (x_channels + new_channels) * height * width + 256 - 1) / 256;
    dense_block_fusion_kernel<<<blocks, 256, 0, stream>>>(output, x, x_new, batch_size, x_channels, new_channels, height, width);
}
