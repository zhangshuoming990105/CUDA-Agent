#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_assignment_kernel(float* output, const float* assignment, const float* clusters2, int batch_size) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    
    if (tid < batch_size * 512 * 32) {
        int batch = tid / (512 * 32);
        int feature = (tid % (512 * 32)) / 32;
        int cluster = tid % 32;
        
        float sum = 0.0f;
        for (int n = 0; n < 100; n++) {
            int idx = batch * 100 * 32 + n * 32 + cluster;
            sum += assignment[idx];
        }
        
        output[tid] = sum * clusters2[feature * 32 + cluster];
    }
}

extern "C" void fused_assignment_launcher(float* output, const float* assignment, const float* clusters2, int batch_size) {
    int blocks = (batch_size * 512 * 32 + 256 - 1) / 256;
    fused_assignment_kernel<<<blocks, 256>>>(output, assignment, clusters2, batch_size);
}
