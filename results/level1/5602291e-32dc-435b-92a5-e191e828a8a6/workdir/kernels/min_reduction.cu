#include <cuda_runtime.h>
#include <float.h>

__global__ void min_reduction_kernel(const float* __restrict__ input, float* __restrict__ output) {
    const int block = blockIdx.x;
    const int tid = threadIdx.x;
    
    // Each block processes 4 output elements
    const int batch = block / 1024;
    const int block_idx = block % 1024;
    const int start_dim2 = block_idx * 4;
    
    const int64_t batch_base = static_cast<int64_t>(batch) * 4096 * 4095;
    
    __shared__ float smin[256][4];
    
    // Initialize shared memory
    for (int i = 0; i < 4; i++) {
        smin[tid][i] = FLT_MAX;
    }
    __syncthreads();
    
    // Each thread reads every 256th element in dim1
    for (int k = tid; k < 4096; k += 256) {
        const int64_t dim1_base = static_cast<int64_t>(k) * 4095;
        
        for (int i = 0; i < 4; i++) {
            const int dim2_val = start_dim2 + i;
            if (dim2_val < 4095) {
                const int64_t idx = batch_base + dim1_base + dim2_val;
                smin[tid][i] = min(smin[tid][i], input[idx]);
            }
        }
    }
    
    __syncthreads();
    
    // Block reduction for each output element
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            for (int i = 0; i < 4; i++) {
                if (start_dim2 + i < 4095) {
                    smin[tid][i] = min(smin[tid][i], smin[tid + s][i]);
                }
            }
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        for (int i = 0; i < 4; i++) {
            const int dim2_val = start_dim2 + i;
            if (dim2_val < 4095) {
                output[static_cast<int64_t>(batch) * 4095 + dim2_val] = smin[0][i];
            }
        }
    }
}

extern "C" void min_reduction_launcher(const float* input, float* output) {
    const int blocks = 128 * 1024;  // 128 batches * 1024 blocks
    min_reduction_kernel<<<blocks, 256>>>(input, output);
}
