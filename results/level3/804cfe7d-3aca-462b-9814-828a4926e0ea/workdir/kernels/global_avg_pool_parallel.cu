#include <cuda_runtime.h>

__global__ void global_avg_pool_parallel_kernel(const float* input, float* output, int batch_size, int channels) {
    int tid = threadIdx.x;
    __shared__ float sum_sh[128];

    int block_idx = blockIdx.x;
    int b = block_idx / channels;
    int c = block_idx % channels;

    sum_sh[tid] = 0.0f;
    __syncthreads();

    int count = 28 * 28;
    for (int i = tid; i < count; i += 128) {
        int idx = b * channels * 28 * 28 + c * 28 * 28 + i;
        sum_sh[tid] += input[idx];
    }

    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            sum_sh[tid] += sum_sh[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[block_idx] = sum_sh[0] / static_cast<float>(count);
    }
}

extern "C" void global_avg_pool_parallel_launcher(const float* input, float* output, int batch_size, int channels,
                                                  cudaStream_t stream) {
    int blocks = batch_size * channels;
    global_avg_pool_parallel_kernel<<<blocks, 128, 0, stream>>>(input, output, batch_size, channels);
}
