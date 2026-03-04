#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float sigmoid_func(float x) {
    return 1.0f / (1.0f + exp(-x));
}

__global__ void fused_pool_sigmoid_sum_kernel(const float* input, float* output) {
    int tid = threadIdx.x;  // Thread index within block
    int bid = blockIdx.x;   // Block index (batch element)

    const int threads_per_block = 1024;  // Use more threads per block
    float sum = 0.0f;

    if (bid < 128 && tid < 1024) {
        // Total work per batch element: 64 features * 95 * 95 pool regions = 577600
        for (int i = tid; i < 577600; i += 1024) {
            int f = i / (95 * 95);       // feature index
            int rem = i % (95 * 95);    // remaining index
            int pr_h = rem / 95;        // pool region height
            int pr_w = rem % 95;        // pool region width

            float avg = 0.0f;
            int start_h = pr_h * 4;
            int start_w = pr_w * 4;

            // Calculate linear indices for 4x4 pool region
            int base_feature = bid * 64 * 382 * 382 + f * 382 * 382;

            // Load all 16 elements consecutively if possible
            for (int k = 0; k < 4; k++) {
                int base_row = base_feature + (start_h + k) * 382 + start_w;
                for (int l = 0; l < 4; l++) {
                    avg += input[base_row + l];
                }
            }

            avg /= 16.0f;
            sum += sigmoid_func(avg);
        }

        // Reduce sum within block
        __shared__ float smem[1024];
        smem[tid] = sum;
        __syncthreads();

        for (int s = 512; s > 0; s >>= 1) {
            if (tid < s) {
                smem[tid] += smem[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            output[bid] = smem[0];
        }
    }
}

// c-interface launcher
extern "C" void fused_pool_sigmoid_sum_launcher(const float* input, float* output, cudaStream_t stream) {
    fused_pool_sigmoid_sum_kernel<<<128, 1024, 0, stream>>>(input, output);
}
