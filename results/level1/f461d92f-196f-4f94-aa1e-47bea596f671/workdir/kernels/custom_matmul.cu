#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    unsigned int mask = 0xffffffff;
    for (int step = 16; step > 0; step >>= 1) {
        val += __shfl_xor_sync(mask, val, step);
    }
    return val;
}

// Optimized matrix multiplication kernel using warp reduction for K=64
__global__ void custom_matmul_kernel(float* C, const float* A, const float* B) {
    int idx = blockIdx.x;
    int row = idx / 32768;
    int col = idx % 32768;

    float sum = 0.0f;

    // Each thread processes a slice of K
    for (int k = threadIdx.x; k < 64; k += 32) {
        sum += A[row * 64 + k] * B[k * 32768 + col];
    }

    // Reduce sum across warp
    sum = warp_reduce_sum(sum);

    if (threadIdx.x == 0) {
        C[idx] = sum;
    }
}

extern "C" void custom_matmul_launcher(float* C, const float* A, const float* B, cudaStream_t stream) {
    dim3 block_dim(32); // One warp per output element
    dim3 grid_dim(32768 * 32768); // One block per output element
    custom_matmul_kernel<<<grid_dim, block_dim, 0, stream>>>(C, A, B);
}
