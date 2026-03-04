// CUDA kernel for 3D average pooling with kernel size 2
#include <cuda_runtime.h>

__global__ void avg_pool_3d_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_elements = 32 * 32 * 16 * 32 * 32;  // Fixed based on input size
    
    if (idx < output_elements) {
        int b = idx / (32 * 16 * 32 * 32);  // batch size 32
        int c = (idx % (32 * 16 * 32 * 32)) / (16 * 32 * 32);  // channels 32
        int d = ((idx % (32 * 16 * 32 * 32)) % (16 * 32 * 32)) / (32 * 32);  // depth 16 (32/2)
        int h = (((idx % (32 * 16 * 32 * 32)) % (16 * 32 * 32)) % (32 * 32)) / 32;  // height 32 (64/2)
        int w = (((idx % (32 * 16 * 32 * 32)) % (16 * 32 * 32)) % (32 * 32)) % 32;  // width 32 (64/2)
        
        // Calculate linear indices for the 8 elements in the pool kernel
        int input_idx000 = b * 32 * 32 * 64 * 64 + c * 32 * 64 * 64 + d*2 * 64 * 64 + h*2 * 64 + w*2;
        int input_idx001 = input_idx000 + 1;
        int input_idx010 = input_idx000 + 64;
        int input_idx011 = input_idx010 + 1;
        int input_idx100 = input_idx000 + 64 * 64;
        int input_idx101 = input_idx100 + 1;
        int input_idx110 = input_idx100 + 64;
        int input_idx111 = input_idx110 + 1;
        
        // Average the 8 elements
        float sum = input[input_idx000] + input[input_idx001] + input[input_idx010] + input[input_idx011] +
                   input[input_idx100] + input[input_idx101] + input[input_idx110] + input[input_idx111];
        output[idx] = sum / 8.0f;
    }
}

extern "C" void avg_pool_3d_launcher(float* output, const float* input) {
    int blocks = (32 * 32 * 16 * 32 * 32 + 127) / 128;
    avg_pool_3d_kernel<<<blocks, 128>>>(output, input);
}