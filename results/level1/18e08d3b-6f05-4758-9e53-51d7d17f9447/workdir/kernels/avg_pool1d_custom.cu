#include <cuda_runtime.h>

__global__ void avg_pool1d_custom_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_size = 64 * 128 * 65537;
    float inv_kernel = 0.125f;
    
    for (int out_pos = idx; out_pos < output_size; out_pos += 256 * gridDim.x) {
        int batch_channel = out_pos / 65537;
        int pos = out_pos % 65537;
        
        int start = pos - 4;
        int batch = batch_channel / 128;
        int channel = batch_channel % 128;
        int base_idx = batch * 128 * 65536 + channel * 65536;
        
        float sum = 0.0f;
        
        // Calculate input positions
        int input_pos[8];
        for (int i = 0; i < 8; i++) {
            input_pos[i] = start + i;
        }
        
        // Load all valid inputs using vector operations where possible
        for (int i = 0; i < 8; i++) {
            int ip = input_pos[i];
            if (ip >= 0 && ip < 65536) {
                sum += input[base_idx + ip];
            }
        }
        
        // Store result
        output[out_pos] = sum * inv_kernel;
    }
}

extern "C" void avg_pool1d_custom_launcher(float* output, const float* input, cudaStream_t stream) {
    int blocks = 4096;  // Use more blocks
    avg_pool1d_custom_kernel<<<blocks, 256, 0, stream>>>(output, input);
}
