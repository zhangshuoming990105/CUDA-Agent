#include <cuda_runtime.h>

__global__ void batch_matrix_mult_optimized_kernel(float* output, const float* A, const float* B) {
    __shared__ float tileA[32][32];
    __shared__ float tileB[32][32];

    int row = blockIdx.y * 32 + threadIdx.y;
    int col = blockIdx.x * 32 + threadIdx.x;
    int batch = blockIdx.z;

    float sum = 0.0f;

    if (batch < 128 && row < 512 && col < 2048) {
        const float* A_batch = A + batch * 512 * 1024;
        const float* B_batch = B + batch * 1024 * 2048;

        // Iterate over tiles of A and B
        for (int tile = 0; tile < (1024 + 32 - 1)/32; tile++) {
            // Load tile from A into shared memory
            if (threadIdx.y < 32 && tile * 32 + threadIdx.x < 1024) {
                tileA[threadIdx.y][threadIdx.x] = A_batch[row * 1024 + tile * 32 + threadIdx.x];
            } else {
                tileA[threadIdx.y][threadIdx.x] = 0.0f;
            }

            // Load tile from B into shared memory
            if (threadIdx.x < 32 && tile * 32 + threadIdx.y < 1024) {
                tileB[threadIdx.y][threadIdx.x] = B_batch[(tile * 32 + threadIdx.y) * 2048 + col];
            } else {
                tileB[threadIdx.y][threadIdx.x] = 0.0f;
            }

            __syncthreads();

            // Accumulate sum using tiles
            for (int k = 0; k < 32; k++) {
                sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
            }

            __syncthreads();
        }

        output[batch * 512 * 2048 + row * 2048 + col] = sum;
    }
}

extern "C" void batch_matrix_mult_optimized_launcher(float* output, const float* A, const float* B, cudaStream_t stream) {
    dim3 blockDim = dim3(32, 32);  // 32x32 tiles
    dim3 gridDim = dim3(2048/32, 512/32, 128);  // 64 cols, 16 rows, 128 batches

    batch_matrix_mult_optimized_kernel<<<gridDim, blockDim, 0, stream>>>(output, A, B);
}
