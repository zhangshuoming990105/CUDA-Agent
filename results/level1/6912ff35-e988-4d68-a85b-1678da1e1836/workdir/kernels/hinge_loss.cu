#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int i = 16; i > 0; i >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, i);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, __shared__ float* smem, int block_size) {
    int tid = threadIdx.x;
    
    // First reduce within warp
    val = warp_reduce_sum(val);
    
    // Write warp sums to shared memory
    if ((tid % 32) == 0) {
        smem[tid / 32] = val;
    }
    __syncthreads();
    
    // Now reduce the warp sums
    int num_warps = block_size / 32;
    if (tid < 32) {
        val = (tid < num_warps) ? smem[tid] : 0.0f;
        val = warp_reduce_sum(val);
    }
    
    return val;
}

__global__ void fused_hinge_loss_sum_kernel(float* output, const float* predictions, const float* targets) {
    const int block_size = 1024;
    const int num_blocks = 2048;

    __shared__ float smem[32];  // 32 warp sums per block

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    float sum = 0.0f;

    const int total_elements = 32768 * 32768;
    const int threads = block_size * num_blocks;

    // Calculate starting index for this thread - use larger steps
    int step = threads * 8;  // 8 elements per iteration
    int base_idx = bid * block_size + tid;

    for (long long i = base_idx * 8LL; i < total_elements; i += step) {
        // Calculate batch indices - all 8 elements belong to the same batch row
        int batch_idx = static_cast<int>(i / 32768LL);
        float t = targets[batch_idx];

        // Load 8 elements from predictions using vectorized loads
        float p[8];
        float4 p4_0 = reinterpret_cast<const float4*>(predictions)[i / 4];
        float4 p4_1 = reinterpret_cast<const float4*>(predictions)[i / 4 + 1];
        
        p[0] = p4_0.x; p[1] = p4_0.y; p[2] = p4_0.z; p[3] = p4_0.w;
        p[4] = p4_1.x; p[5] = p4_1.y; p[6] = p4_1.z; p[7] = p4_1.w;

        // Calculate values
        for (int j = 0; j < 8; j++) {
            float val = 1.0f - p[j] * t;
            sum += max(val, 0.0f);
        }
    }

    // Reduce within block
    sum = block_reduce_sum(sum, smem, block_size);

    if (tid == 0) {
        output[bid] = sum;
    }
}

__global__ void sum_reduction_kernel(float* output, const float* block_sums, int num_blocks) {
    const int block_size = 1024;
    __shared__ float smem[32];

    const int tid = threadIdx.x;

    float sum = 0.0f;

    // Read block sums
    for (int i = tid; i < num_blocks; i += block_size) {
        sum += block_sums[i];
    }

    // Reduce within block
    sum = block_reduce_sum(sum, smem, block_size);

    if (tid == 0) {
        *output = sum;
    }
}

extern "C" void fused_hinge_loss_sum_launcher(float* output, const float* predictions, const float* targets, cudaStream_t stream) {
    const int num_blocks = 2048;

    // Allocate temporary storage for block sums
    float* d_block_sums;
    cudaMalloc(&d_block_sums, num_blocks * sizeof(float));

    // Step 1: Compute sum of each block
    fused_hinge_loss_sum_kernel<<<num_blocks, 1024, 32 * sizeof(float), stream>>>(d_block_sums, predictions, targets);

    // Step 2: Reduce block sums to total sum
    sum_reduction_kernel<<<1, 1024, 32 * sizeof(float), stream>>>(output, d_block_sums, num_blocks);

    // Free temporary storage
    cudaFree(d_block_sums);
}
