#include <cuda_runtime.h>

__global__ void fused_matmul_sum_kernel(float* output, const float* x, const float* weight) {
    int tid = blockIdx.x;  // Each block processes one sample in the batch (1024 blocks)
    int thread_idx = threadIdx.x;
    
    if (tid < 1024 && thread_idx < 128) {  // Split work
        float sum = 0.0f;
        
        // Each thread processes 64 iterations
        for (int i = thread_idx; i < 8192; i += 128) {
            float val = 0.0f;
            const float* x_row = x + tid * 8192;
            const float* w_col = weight + i * 8192;
            
            // Dot product of x_row with w_col
            for (int j = 0; j < 8192; j++) {
                val += x_row[j] * w_col[j];
            }
            
            sum += val / 2.0f;
        }
        
        // Reduce sum across threads within a block
        __shared__ float shared_sum[128];
        shared_sum[thread_idx] = sum;
        __syncthreads();
        
        for (int s = 64; s > 0; s >>= 1) {
            if (thread_idx < s) {
                shared_sum[thread_idx] += shared_sum[thread_idx + s];
            }
            __syncthreads();
        }
        
        if (thread_idx == 0) {
            output[tid * 1 + 0] = shared_sum[0] * 1.5f;
        }
    }
}

extern "C" void fused_matmul_sum_launcher(float* output, const float* x, const float* weight) {
    int blocks = 1024;  // One block per sample in batch
    int threads = 128;  // Threads per block
    
    fused_matmul_sum_kernel<<<blocks, threads>>>(output, x, weight);
}
