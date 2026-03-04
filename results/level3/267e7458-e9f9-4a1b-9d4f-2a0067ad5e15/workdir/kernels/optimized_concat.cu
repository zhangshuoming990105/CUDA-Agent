#include <cuda_runtime.h>

__global__ void optimized_concat_kernel(float* output, const float* x1, const float* x3) {
    int idx = blockIdx.x * 512 + threadIdx.x;
    int total_elements = 128 * 128 * 256 * 256;  // Fixed for our specific case
    
    float vals[4];
    
    while (idx < total_elements / 4) {
        int output_idx = idx * 4;
        
        int n = output_idx / (128 * 256 * 256);
        int c = (output_idx % (128 * 256 * 256)) / (256 * 256);
        int hw_base = output_idx % (256 * 256);
        
        if (c < 64) {
            // Read from x1
            vals[0] = x1[n * 64 * 256 * 256 + c * 256 * 256 + hw_base];
            vals[1] = x1[n * 64 * 256 * 256 + c * 256 * 256 + hw_base + 1];
            vals[2] = x1[n * 64 * 256 * 256 + c * 256 * 256 + hw_base + 2];
            vals[3] = x1[n * 64 * 256 * 256 + c * 256 * 256 + hw_base + 3];
        } else {
            // Read from x3
            int c3 = c - 64;
            vals[0] = x3[n * 64 * 256 * 256 + c3 * 256 * 256 + hw_base];
            vals[1] = x3[n * 64 * 256 * 256 + c3 * 256 * 256 + hw_base + 1];
            vals[2] = x3[n * 64 * 256 * 256 + c3 * 256 * 256 + hw_base + 2];
            vals[3] = x3[n * 64 * 256 * 256 + c3 * 256 * 256 + hw_base + 3];
        }
        
        // Write 4 elements at once
        float4* out_f4 = reinterpret_cast<float4*>(output + output_idx);
        *out_f4 = make_float4(vals[0], vals[1], vals[2], vals[3]);
        
        idx += gridDim.x * 512;
    }
}

extern "C" void optimized_concat_launcher(float* output, const float* x1, const float* x3, cudaStream_t stream) {
    int blocks = 1024 * 16;  // Tuned for NVIDIA H20
    optimized_concat_kernel<<<blocks, 512, 0, stream>>>(output, x1, x3);
}