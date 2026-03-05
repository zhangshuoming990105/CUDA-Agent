#include <cuda_runtime.h>
#include <float.h>

__global__ void argmin_dim1_kernel(const float* input, long* output) {
    int tid = blockIdx.x * 512 + threadIdx.x;
    int total_elements = 128 * 4095;

    if (tid < total_elements) {
        int batch = tid / 4095;
        int d2 = tid % 4095;
        
        int batch_base = batch * 4096 * 4095;
        float min_val = FLT_MAX;
        long min_idx = -1;
        
        const float* d1_ptr = input + batch_base + d2;
        const int step = 4095;
        
        // Unroll the loop more aggressively
        #pragma unroll(128)
        for (int d1 = 0; d1 < 4096; d1 += 4) {
            float v0 = d1_ptr[d1 * step];
            float v1 = d1_ptr[(d1 + 1) * step];
            float v2 = d1_ptr[(d1 + 2) * step];
            float v3 = d1_ptr[(d1 + 3) * step];
            
            if (v0 < min_val) { min_val = v0; min_idx = d1; }
            if (v1 < min_val) { min_val = v1; min_idx = d1 + 1; }
            if (v2 < min_val) { min_val = v2; min_idx = d1 + 2; }
            if (v3 < min_val) { min_val = v3; min_idx = d1 + 3; }
        }
        
        output[tid] = min_idx;
    }
}

extern "C" void argmin_dim1_launcher(const float* input, long* output, cudaStream_t stream) {
    int blocks = (128 * 4095 + 512 - 1) / 512;
    argmin_dim1_kernel<<<blocks, 512, 0, stream>>>(input, output);
}
