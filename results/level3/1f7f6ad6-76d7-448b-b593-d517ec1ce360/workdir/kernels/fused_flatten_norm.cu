#include <cuda_runtime.h>

__global__ void fused_flatten_norm_kernel(float* output, const float* input) {
    int tid = blockIdx.x;
    
    if (tid < 2048) {
        float sum = 0.0f;
        
        // Calculate L2 norm
        for (int i = 0; i < 512 * 32; i++) {
            int idx = tid * 512 * 32 + i;
            float val = input[idx];
            sum += val * val;
        }
        
        float inv_norm = rsqrt(sum + 1e-8);
        
        // Normalize each element
        for (int i = 0; i < 512 * 32; i++) {
            int idx = tid * 512 * 32 + i;
            output[idx] = input[idx] * inv_norm;
        }
    }
}

extern "C" void fused_flatten_norm_launcher(float* output, const float* input) {
    int blocks = 2048;
    fused_flatten_norm_kernel<<<blocks, 256>>>(output, input);
}
