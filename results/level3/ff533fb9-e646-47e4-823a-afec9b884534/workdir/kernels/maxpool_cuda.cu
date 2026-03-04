#include <cuda_runtime.h>

__global__ void max_pool_kernel(const float* input, float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 1024 * 96 * 27 * 27; // For first max pool
    
    if (idx < output_size) {
        int batch = idx / (96 * 27 * 27);
        int channel = (idx % (96 * 27 * 27)) / (27 * 27);
        int out_h = (idx % (27 * 27)) / 27;
        int out_w = idx % 27;
        
        int start_h = out_h * 2;
        int start_w = out_w * 2;
        
        float max_val = -INFINITY;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                int in_h = start_h + i;
                int in_w = start_w + j;
                int input_idx = batch * 96 * 55 * 55 + channel * 55 * 55 + in_h * 55 + in_w;
                max_val = max(max_val, input[input_idx]);
            }
        }
        
        output[idx] = max_val;
    }
}

__global__ void max_pool_kernel2(const float* input, float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 1024 * 256 * 13 * 13; // For second max pool
    
    if (idx < output_size) {
        int batch = idx / (256 * 13 * 13);
        int channel = (idx % (256 * 13 * 13)) / (13 * 13);
        int out_h = (idx % (13 * 13)) / 13;
        int out_w = idx % 13;
        
        int start_h = out_h * 2;
        int start_w = out_w * 2;
        
        float max_val = -INFINITY;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                int in_h = start_h + i;
                int in_w = start_w + j;
                int input_idx = batch * 256 * 27 * 27 + channel * 27 * 27 + in_h * 27 + in_w;
                max_val = max(max_val, input[input_idx]);
            }
        }
        
        output[idx] = max_val;
    }
}

__global__ void max_pool_kernel3(const float* input, float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 1024 * 256 * 6 * 6; // For third max pool
    
    if (idx < output_size) {
        int batch = idx / (256 * 6 * 6);
        int channel = (idx % (256 * 6 * 6)) / (6 * 6);
        int out_h = (idx % (6 * 6)) / 6;
        int out_w = idx % 6;
        
        int start_h = out_h * 2;
        int start_w = out_w * 2;
        
        float max_val = -INFINITY;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                int in_h = start_h + i;
                int in_w = start_w + j;
                int input_idx = batch * 256 * 13 * 13 + channel * 13 * 13 + in_h * 13 + in_w;
                max_val = max(max_val, input[input_idx]);
            }
        }
        
        output[idx] = max_val;
    }
}

extern "C" void max_pool_launcher1(const float* input, float* output) {
    int output_size = 1024 * 96 * 27 * 27;
    int blocks = (output_size + 127) / 128;
    max_pool_kernel<<<blocks, 128>>>(input, output);
}

extern "C" void max_pool_launcher2(const float* input, float* output) {
    int output_size = 1024 * 256 * 13 * 13;
    int blocks = (output_size + 127) / 128;
    max_pool_kernel2<<<blocks, 128>>>(input, output);
}

extern "C" void max_pool_launcher3(const float* input, float* output) {
    int output_size = 1024 * 256 * 6 * 6;
    int blocks = (output_size + 127) / 128;
    max_pool_kernel3<<<blocks, 128>>>(input, output);
}
