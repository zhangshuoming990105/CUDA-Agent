#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    unsigned int mask = 0xffffffff;
    for (int i = 16; i > 0; i >>= 1) {
        val += __shfl_xor_sync(mask, val, i);
    }
    return val;
}

__global__ void fused_mse_kernel(float* output, const float* predictions, const float* targets) {
    const int BLOCK_SIZE = 256;
    __shared__ float smem[32];

    int tid = threadIdx.x;
    int block_idx = blockIdx.x;

    float sum = 0.0f;

    // Use float4 for vectorized loads
    const float4* p4 = reinterpret_cast<const float4*>(predictions);
    const float4* t4 = reinterpret_cast<const float4*>(targets);

    int64_t total_elements = 32768LL * 32768LL;
    int64_t total_float4 = total_elements / 4LL;

    // Use many blocks for better GPU utilization
    int64_t step = static_cast<int64_t>(BLOCK_SIZE) * static_cast<int64_t>(78 * 128);  // 78 SMs * 128 blocks = 9984 blocks

    for (int64_t i = static_cast<int64_t>(tid) + static_cast<int64_t>(block_idx) * static_cast<int64_t>(BLOCK_SIZE); 
         i < total_float4; 
         i += step) {
        float4 p_val = p4[i];
        float4 t_val = t4[i];

        float diff0 = p_val.x - t_val.x;
        float diff1 = p_val.y - t_val.y;
        float diff2 = p_val.z - t_val.z;
        float diff3 = p_val.w - t_val.w;

        sum += diff0 * diff0 + diff1 * diff1 + diff2 * diff2 + diff3 * diff3;
    }

    // Block reduce sum
    sum = warp_reduce_sum(sum);
    
    int warp_idx = tid / 32;
    if (tid % 32 == 0) {
        smem[warp_idx] = sum;
    }
    __syncthreads();

    if (tid < 8) {  // 256/32 = 8
        float val = smem[tid];
        val = warp_reduce_sum(val);
        if (tid == 0) {
            output[block_idx] = val;
        }
    }
}

__global__ void final_mean_kernel(float* output, const float* block_sums) {
    __shared__ float smem[32];

    int tid = threadIdx.x;
    float sum = 0.0f;

    // Fixed to 78*128 = 9984 blocks
    for (int i = tid; i < 78 * 128; i += 32) {
        sum += block_sums[i];
    }

    sum = warp_reduce_sum(sum);

    if (tid == 0) {
        float total_elements = 32768.0f * 32768.0f;
        *output = sum / total_elements;
    }
}

extern "C" void fused_mse_launcher(
    float* output,
    const float* predictions,
    const float* targets,
    cudaStream_t stream
) {
    const int BLOCK_SIZE = 256;
    const int NUM_BLOCKS = 78 * 128;  // 78 SMs * 128 blocks = 9984 blocks

    float* block_sums;
    cudaMalloc(&block_sums, NUM_BLOCKS * sizeof(float));

    fused_mse_kernel<<<NUM_BLOCKS, BLOCK_SIZE, 32 * sizeof(float), stream>>>(
        block_sums, predictions, targets
    );

    final_mean_kernel<<<1, 32, 0, stream>>>(
        output, block_sums
    );

    cudaFree(block_sums);
}
