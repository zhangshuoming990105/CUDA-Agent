#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_min(float val) {
    unsigned int mask = 0xffffffff;
    
    for (int step = 16; step > 0; step >>= 1) {
        val = min(val, __shfl_xor_sync(mask, val, step));
    }
    
    return val;
}

__global__ void fused_scale_min_kernel(float* output, const float* input) {
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = blockIdx.x;
    
    int batch_size = 64;
    int height = 254;
    int width = 254;
    
    // Each warp processes one output element
    if (warp_id < batch_size * height * width) {
        int b = warp_id / (height * width);
        int hw = warp_id % (height * width);
        
        float min_val = float('inf');
        
        const int step = height * width;
        const float* base = input + b * 128 * step + hw;
        
        // Each thread processes multiple channels
        for (int c = tid; c < 128; c += 32) {
            float val = base[c * step] * 2.0f;
            min_val = min(min_val, val);
        }
        
        // Reduce within warp
        min_val = warp_reduce_min(min_val);
        
        if (tid == 0) {
            output[warp_id] = min_val;
        }
    }
}

extern "C" void fused_scale_min_launcher(float* output, const float* input) {
    int blocks = 64 * 254 * 254;
    fused_scale_min_kernel<<<blocks, 32>>>(output, input);
}
