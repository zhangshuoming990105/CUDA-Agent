#include <cuda_runtime.h>

__global__ void depthwise_conv_kernel(const float* input, const float* weight, float* output) {
    int idx = blockIdx.x * 256 + threadIdx.x; // 256 threads per block for better occupancy
    int output_size = 16 * 64 * 512 * 512;

    // Each thread processes 1 output element
    if (idx < output_size) {
        int batch = idx / (64 * 512 * 512);
        int channel = (idx % (64 * 512 * 512)) / (512 * 512);
        int row = ((idx % (64 * 512 * 512)) % (512 * 512)) / 512;
        int col = ((idx % (64 * 512 * 512)) % (512 * 512)) % 512;
        
        float sum = 0.0f;
        
        // Load the 3x3 kernel for this channel
        float kernel[9];
        int kernel_base = channel * 1 * 3 * 3;
        kernel[0] = weight[kernel_base + 0 * 3 + 0];
        kernel[1] = weight[kernel_base + 0 * 3 + 1];
        kernel[2] = weight[kernel_base + 0 * 3 + 2];
        kernel[3] = weight[kernel_base + 1 * 3 + 0];
        kernel[4] = weight[kernel_base + 1 * 3 + 1];
        kernel[5] = weight[kernel_base + 1 * 3 + 2];
        kernel[6] = weight[kernel_base + 2 * 3 + 0];
        kernel[7] = weight[kernel_base + 2 * 3 + 1];
        kernel[8] = weight[kernel_base + 2 * 3 + 2];
        
        // Calculate input base for this batch and channel
        int input_base = batch * 64 * 512 * 512 + channel * 512 * 512;
        
        // Kernel size 3x3, stride 1, padding 1
        int k_indices[9] = {-513, -512, -511, -1, 0, 1, 511, 512, 513};
        for (int k = 0; k < 9; k++) {
            int in_row = row + (k / 3) - 1;
            int in_col = col + (k % 3) - 1;
            
            if (in_row >= 0 && in_row < 512 && in_col >= 0 && in_col < 512) {
                int input_idx = input_base + in_row * 512 + in_col;
                sum += input[input_idx] * kernel[k];
            }
        }
        
        output[idx] = sum;
    }
}

extern "C" void depthwise_conv_launcher(const float* input, const float* weight, float* output) {
    int output_size = 16 * 64 * 512 * 512;
    int blocks = (output_size + 256 - 1) / 256;
    
    depthwise_conv_kernel<<<blocks, 256>>>(input, weight, output);
}
