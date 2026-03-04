#include <cuda_runtime.h>

__global__ void batch_matrix_mult_kernel(float* output, const float* A, const float* B) {
    int row = blockIdx.y;
    int col = blockIdx.x;
    int batch = blockIdx.z;

    float sum = 0.0f;

    // Each block processes one (row, col) pair per batch
    if (batch < 128 && row < 512 && col < 2048) {
        const float* A_batch = A + batch * 512 * 1024;
        const float* B_batch = B + batch * 1024 * 2048;
        
        // 1024 iterations needed for k
        for (int k = 0; k < 1024; k++) {
            sum += A_batch[row * 1024 + k] * B_batch[k * 2048 + col];
        }
        
        output[batch * 512 * 2048 + row * 2048 + col] = sum;
    }
}

extern "C" void batch_matrix_mult_launcher(float* output, const float* A, const float* B, cudaStream_t stream) {
    dim3 blockDim = dim3(1, 1);  // Each block processes one element in output
    dim3 gridDim = dim3(2048, 512, 128);  // 2048 cols, 512 rows, 128 batches

    batch_matrix_mult_kernel<<<gridDim, blockDim, 0, stream>>>(output, A, B);
}
