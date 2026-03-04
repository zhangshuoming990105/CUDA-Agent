
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_sigmoid_sum_kernel(float* output, const float* input) {
    const int block_size = 1024;
    __shared__ float sum_block[1024];

    int tid = threadIdx.x;
    float sum = 0.0f;

    // Each block processes one batch element (128 blocks total)
    int batch_idx = blockIdx.x;

    // Step 1: Read input data and accumulate sum
    for (int i = tid; i < 32768; i += block_size) {
        float val = input[batch_idx * 32768 + i];
        sum += 1.0f / (1.0f + exp(-val));  // Sigmoid
    }

    // Step 2: Reduce sum within block
    sum_block[tid] = sum;
    __syncthreads();

    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum_block[tid] += sum_block[tid + s];
        }
        __syncthreads();
    }

    // Step 3: Write output
    if (tid == 0) {
        output[batch_idx * 1 + 0] = sum_block[0];
    }
}

extern "C" void fused_sigmoid_sum_launcher(float* output, const float* input, cudaStream_t stream) {
    const int blocks = 128;  // One block per batch element
    const int threads = 1024;

    fused_sigmoid_sum_kernel<<<blocks, threads, 0, stream>>>(output, input);
}
