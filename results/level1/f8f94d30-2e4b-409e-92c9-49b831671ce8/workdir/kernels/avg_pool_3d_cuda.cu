#include <cuda_runtime.h>

__global__ void avg_pool_3d_kernel(const float* input, float* output) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_size = 16 * 32 * 64 * 64 * 128;
    
    if (idx < output_size) {
        // Calculate output coordinates
        int b = idx / (32 * 64 * 64 * 128);
        int rem = idx % (32 * 64 * 64 * 128);
        int c = rem / (64 * 64 * 128);
        rem = rem % (64 * 64 * 128);
        int d_out = rem / (64 * 128);
        int h_out = (rem % (64 * 128)) / 128;
        int w_out = rem % 128;
        
        // Calculate input coordinates for the 3x3x3 kernel
        float sum = 0.0f;
        int total_elements = 27; // 3x3x3
        
        for (int kd = 0; kd < 3; kd++) {
            int d_in = d_out * 2 + kd - 1; // stride=2, padding=1
            if (d_in >= 0 && d_in < 128) {
                for (int kh = 0; kh < 3; kh++) {
                    int h_in = h_out * 2 + kh - 1;
                    if (h_in >= 0 && h_in < 128) {
                        for (int kw = 0; kw < 3; kw++) {
                            int w_in = w_out * 2 + kw - 1;
                            if (w_in >= 0 && w_in < 256) {
                                int input_idx = b * 32 * 128 * 128 * 256 + 
                                               c * 128 * 128 * 256 + 
                                               d_in * 128 * 256 + 
                                               h_in * 256 + 
                                               w_in;
                                sum += input[input_idx];
                            }
                            // else: add 0.0 for padding
                        }
                    }
                }
            }
        }
        
        output[idx] = sum / static_cast<float>(total_elements);
    }
}

extern "C" void avg_pool_3d_launcher(const float* input, float* output, cudaStream_t stream) {
    int output_size = 16 * 32 * 64 * 64 * 128;
    int blocks = (output_size + 255) / 256;
    
    avg_pool_3d_kernel<<<blocks, 256, 0, stream>>>(input, output);
}
