#include <cuda_runtime.h>

__global__ void optimized_pointwise_conv_kernel(const float* input, const float* weight, const float* bias, float* output) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_size = 16 * 128 * 1024 * 1024; // Fixed dimensions
    
    while (idx < output_size) {
        // Calculate coordinates
        int n = idx / (128 * 1024 * 1024);  // 16 batches
        int rem = idx % (128 * 1024 * 1024);
        int c_out = rem / (1024 * 1024);    // 128 channels
        int spatial_idx = rem % (1024 * 1024); // 1024x1024
        
        float sum = 0.0f;
        
        // Input: (16, 64, 1024, 1024)
        // Weight: (128, 64, 1, 1)
        const float* weight_row = weight + c_out * 64 * 1 * 1;
        const float* input_n = input + n * 64 * 1024 * 1024;
        
        for (int c_in = 0; c_in < 64; ++c_in) {
            const float* input_c = input_n + c_in * 1024 * 1024;
            sum += input_c[spatial_idx] * weight_row[c_in * 1 * 1];
        }
        
        if (bias) {
            output[idx] = sum + bias[c_out];
        } else {
            output[idx] = sum;
        }
        
        idx += 256 * 1024 * 32; // 256*1024*32 = 8388608 blocks, adjust as needed
    }
}

extern "C" void optimized_pointwise_conv_launcher(const float* input, const float* weight, const float* bias, float* output, cudaStream_t stream) {
    dim3 grid_dim(1024 * 32);  // 32768 blocks
    dim3 block_dim(256);       // 256 threads
    
    optimized_pointwise_conv_kernel<<<grid_dim, block_dim, 0, stream>>>(input, weight, bias, output);
}
