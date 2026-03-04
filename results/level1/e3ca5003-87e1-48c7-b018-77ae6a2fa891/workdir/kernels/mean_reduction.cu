#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduction(float val) {
    unsigned int mask = 0xffffffff;
    for (int i = 16; i > 0; i >>= 1) {
        val += __shfl_xor_sync(mask, val, i);
    }
    return val;
}

__global__ void mean_reduction_kernel(const float* __restrict__ input, float* __restrict__ output) {
    const int block_size = 1024;
    __shared__ float sum_smem[128];
    
    int tid = threadIdx.x;
    int block_idx = blockIdx.x;
    
    // Each block processes one output element: (batch, dim2) = (block_idx / 4095, block_idx % 4095)
    int output_idx = block_idx;
    int batch = output_idx / 4095;
    int dim2 = output_idx % 4095;
    float sum = 0.0f;
    
    // Step through dim1 (4096 elements) using threadIdx.x and block_size
    for (int i = tid; i < 4096; i += block_size) {
        int input_idx = batch * 4096 * 4095 + i * 4095 + dim2;
        sum += input[input_idx];
    }
    
    // Perform warp reduction first
    sum = warp_reduction(sum);
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    
    // Write warp reductions to shared memory
    if (lane_id == 0) {
        sum_smem[warp_id] = sum;
    }
    __syncthreads();
    
    // Now perform block reduction on shared memory (128 elements)
    if (warp_id == 0) {
        float val = 0.0f;
        if (lane_id < 128) {
            val = sum_smem[lane_id];
        } else {
            val = 0.0f;
        }
        
        // Use warp reduction on the first warp
        val = warp_reduction(val);
        
        if (lane_id == 0) {
            output[output_idx] = val / 4096.0f;
        }
    }
}

extern "C" void mean_reduction_launcher(const float* input, float* output, cudaStream_t stream) {
    const int output_elements = 128 * 4095;
    const int blocks = output_elements;
    const int threads_per_block = 1024;
    
    mean_reduction_kernel<<<blocks, threads_per_block, 128 * sizeof(float), stream>>>(input, output);
}
