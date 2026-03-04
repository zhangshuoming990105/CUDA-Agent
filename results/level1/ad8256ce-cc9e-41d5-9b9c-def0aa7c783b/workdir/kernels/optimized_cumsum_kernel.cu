#include <cuda_runtime.h>

__global__ void optimized_cumsum_kernel(float* output, const float* input) {
    int block = blockIdx.x; // Each block processes one output row
    __shared__ float smem[32769];

    if (block < 32767 && threadIdx.x < 32769) {
        float val = 0.0f;
        if (threadIdx.x == 0) {
            // First element is 0
            smem[0] = 0.0f;
        } else if (threadIdx.x <= 32768) {
            // Get from input
            smem[threadIdx.x] = input[block * 32768 + (threadIdx.x - 1)];
        } else {
            smem[threadIdx.x] = 0.0f;
        }
        __syncthreads();

        // Kogge-Stone adder like scan
        for (int step = 1; step < 32769; step <<= 1) {
            float sum = 0.0f;
            if (step <= threadIdx.x) {
                sum = smem[threadIdx.x - step] + smem[threadIdx.x];
            }
            __syncthreads();
            if (step <= threadIdx.x) {
                smem[threadIdx.x] = sum;
            }
            __syncthreads();
        }

        // Write output
        output[block * 32769 + threadIdx.x] = smem[threadIdx.x];
    }
}

extern "C" void optimized_cumsum_launcher(float* output, const float* input, cudaStream_t stream) {
    optimized_cumsum_kernel<<<32767, 1024, 0, stream>>>(output, input);
}
