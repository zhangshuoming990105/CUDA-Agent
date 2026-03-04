#include <cuda_runtime.h>

__global__ void fused_nchw_to_nhwc_kernel(const float* input, float* output) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = 8 * 3 * 16 * 128 * 128; // Fixed input size
    
    if (idx < total_elements) {
        // Input is NCHW: (N, C, D, H, W) = (8, 3, 16, 128, 128)
        int n = idx / (3 * 16 * 128 * 128);
        int rem = idx % (3 * 16 * 128 * 128);
        int c = rem / (16 * 128 * 128);
        rem = rem % (16 * 128 * 128);
        int d = rem / (128 * 128);
        rem = rem % (128 * 128);
        int h = rem / 128;
        int w = rem % 128;
        
        // Output is NHWC: (N, D, H, W, C)
        int output_idx = ((n * 16 + d) * 128 + h) * 128 + w;
        output[output_idx * 3 + c] = input[idx];
    }
}

extern "C" void fused_nchw_to_nhwc_launcher(const float* input, float* output, cudaStream_t stream) {
    int blocks = (8 * 3 * 16 * 128 * 128 + 256 - 1) / 256;
    fused_nchw_to_nhwc_kernel<<<blocks, 256, 0, stream>>>(input, output);
}
