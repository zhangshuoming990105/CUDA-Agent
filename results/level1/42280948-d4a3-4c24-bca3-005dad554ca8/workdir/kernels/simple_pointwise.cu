#include <cuda_runtime.h>

__global__ void simple_pointwise_kernel(const float* input, const float* weight, const float* bias, float* output) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    const int output_size = 16 * 128 * 1024 * 1024;
    
    while (idx < output_size) {
        // Calculate coordinates using integer division
        int rem = idx;
        
        int w = rem % 1024;
        rem = rem / 1024;
        
        int h = rem % 1024;
        rem = rem / 1024;
        
        int c_out = rem % 128;
        int batch = rem / 128;
        
        float sum = 0.0f;
        const float* w_base = weight + c_out * 64;  // since kernel size is 1x1
        
        for (int c_in = 0; c_in < 64; c_in++) {
            int i_idx = batch * 64 * 1024 * 1024 + c_in * 1024 * 1024 + h * 1024 + w;
            sum += input[i_idx] * w_base[c_in];  // weight is (out_channels, in_channels, 1, 1)
        }
        
        output[idx] = sum + (bias ? bias[c_out] : 0.0f);
        idx += 256 * gridDim.x;
    }
}

extern "C" void simple_pointwise_launcher(const float* input, const float* weight, const float* bias, float* output, cudaStream_t stream) {
    const int blocks_per_sm = 4;  // Tuned for H20
    const int num_sms = 78;       // H20 has 78 SMs
    const int grid_size = num_sms * blocks_per_sm * 128;
    
    dim3 grid_dim(grid_size);
    dim3 block_dim(256);
    
    simple_pointwise_kernel<<<grid_dim, block_dim, 0, stream>>>(input, weight, bias, output);
}
