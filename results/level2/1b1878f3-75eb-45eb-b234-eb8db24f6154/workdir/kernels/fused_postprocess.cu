#include <cuda_runtime.h>

__global__ void fused_postprocess_kernel(float* output, const float* matmul_result) {
    int tid = blockIdx.x;  // Each block processes one sample in the batch (1024 blocks)
    int thread_idx = threadIdx.x;
    
    if (tid < 1024 && thread_idx < 1024) {  // Split work for 8192 hidden units
        float sum = 0.0f;
        
        // Each thread processes 8 iterations of 1024 elements
        for (int i = thread_idx; i < 8192; i += 1024) {
            sum += matmul_result[tid * 8192 + i] / 2.0f;
        }
        
        // Reduce sum across threads within a block
        __shared__ float shared_sum[1024];
        shared_sum[thread_idx] = sum;
        __syncthreads();
        
        for (int s = 512; s > 0; s >>= 1) {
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

extern "C" void fused_postprocess_launcher(float* output, const float* matmul_result) {
    int blocks = 1024;  // One block per sample in batch
    int threads = 1024;  // Threads per block
    
    fused_postprocess_kernel<<<blocks, threads>>>(output, matmul_result);
}
