#include <cuda_runtime.h>

__global__ void fused_nhwc_to_nchw_kernel(const float* input, float* output) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = 8 * 64 * 14 * 124 * 122; // Fixed output size
    
    if (idx < total_elements) {
        // Output is NCHW: (N, C, D, H, W) = (8, 64, 14, 124, 122)
        int n = idx / (64 * 14 * 124 * 122);
        int rem = idx % (64 * 14 * 124 * 122);
        int c = rem / (14 * 124 * 122);
        rem = rem % (14 * 124 * 122);
        int d = rem / (124 * 122);
        rem = rem % (124 * 122);
        int h = rem / 122;
        int w = rem % 122;
        
        // Input is NHWC: (N, D, H, W, C)
        int input_idx = ((n * 14 + d) * 124 + h) * 122 + w;
        output[idx] = input[input_idx * 64 + c];
    }
}

extern "C" void fused_nhwc_to_nchw_launcher(const float* input, float* output, cudaStream_t stream) {
    int blocks = (8 * 64 * 14 * 124 * 122 + 256 - 1) / 256;
    fused_nhwc_to_nchw_kernel<<<blocks, 256, 0, stream>>>(input, output);
}
