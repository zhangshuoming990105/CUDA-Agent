#include <cuda_runtime.h>

__global__ void pointwise_conv_kernel(const float* input, const float* weight, const float* bias, float* output) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_size = 16 * 128 * 1024 * 1024; // Fixed for given dimensions
    
    while (idx < output_size) {
        int batch = idx / (128 * 1024 * 1024);
        int channel_out = (idx % (128 * 1024 * 1024)) / (1024 * 1024);
        int spatial = idx % (1024 * 1024);
        
        float sum = 0.0f;
        for (int c = 0; c < 64; c++) {
            float in_val = input[(batch * 64 + c) * 1024 * 1024 + spatial];
            float w_val = weight[(channel_out * 64 + c)];
            sum += in_val * w_val;
        }
        
        if (bias != nullptr) {
            output[idx] = sum + bias[channel_out];
        } else {
            output[idx] = sum;
        }
        
        idx += 256 * gridDim.x;
    }
}

extern "C" void pointwise_conv_launcher(const float* input, const float* weight, const float* bias, float* output, cudaStream_t stream) {
    dim3 grid_dim(1024 * 128); // 128K blocks
    dim3 block_dim(256); // 256 threads per block
    
    pointwise_conv_kernel<<<grid_dim, block_dim, 0, stream>>>(input, weight, bias, output);
}
