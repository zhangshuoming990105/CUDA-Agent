#include <cuda_runtime.h>

__global__ void depthwise_conv_forward_kernel(
    const float* input, const float* weight, const float* bias, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Input dimensions: batch_size=16, channels=64, height=512, width=512
    // Output dimensions: batch_size=16, channels=64, height=510, width=510 (kernel=3, stride=1, padding=0)
    int output_size = 16 * 64 * 510 * 510;
    
    if (idx < output_size) {
        int batch = idx / (64 * 510 * 510);
        int channel = (idx % (64 * 510 * 510)) / (510 * 510);
        int row = ((idx % (64 * 510 * 510)) % (510 * 510)) / 510;
        int col = ((idx % (64 * 510 * 510)) % (510 * 510)) % 510;
        
        float sum = 0.0f;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                int in_row = row + i;
                int in_col = col + j;
                if (in_row >= 0 && in_row < 512 && in_col >= 0 && in_col < 512) {
                    int in_idx = batch * 64 * 512 * 512 + channel * 512 * 512 + in_row * 512 + in_col;
                    int w_idx = channel * 3 * 3 + i * 3 + j;
                    sum += input[in_idx] * weight[w_idx];
                }
            }
        }
        
        if (bias != nullptr) {
            output[idx] = sum + bias[channel];
        } else {
            output[idx] = sum;
        }
    }
}

extern "C" void depthwise_conv_launcher(
    const float* input, const float* weight, const float* bias, float* output) {
    int block_size = 256;
    int output_size = 16 * 64 * 510 * 510;
    int grid_size = (output_size + block_size - 1) / block_size;
    
    depthwise_conv_forward_kernel<<<grid_size, block_size>>>(input, weight, bias, output);
}
