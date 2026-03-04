#include <cuda_runtime.h>

__global__ void custom_conv1d_kernel(float* output, const float* input, const float* weight) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_size = 64 * 128 * 174758;
    
    if (idx < output_size) {
        int batch = idx / (128 * 174758);
        int channel_out = (idx % (128 * 174758)) / 174758;
        int pos_out = idx % 174758;
        
        float sum = 0.0f;
        
        // For each kernel element in reverse order
        for (int k = 0; k < 3; k++) {
            // Correct formula: pos_in = pos_out * stride + k * dilation
            int pos_in = pos_out * 3 + k * 4;
            
            if (pos_in >= 0 && pos_in < 524280) {
                for (int channel_in = 0; channel_in < 64; channel_in++) {
                    int in_idx = batch * 64 * 524280 + channel_in * 524280 + pos_in;
                    int w_idx = channel_out * 64 * 3 + channel_in * 3 + k;
                    
                    sum += input[in_idx] * weight[w_idx];
                }
            }
        }
        
        output[idx] = sum;
    }
}

extern "C" void custom_conv1d_launcher(float* output, const float* input, const float* weight) {
    int output_size = 64 * 128 * 174758;
    int block_size = 256;
    int grid_size = (output_size + block_size - 1) / block_size;
    
    custom_conv1d_kernel<<<grid_size, block_size>>>(output, input, weight);
}
