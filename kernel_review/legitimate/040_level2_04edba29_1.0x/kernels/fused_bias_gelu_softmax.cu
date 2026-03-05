#include <cuda_runtime.h>

__device__ __forceinline__ float gelu_activation(float x) {
    const float cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
    return x * cdf;
}

__global__ void fused_bias_gelu_softmax_kernel(float* output, const float* matmul_out, const float* bias, int batch_size, int features) {
    __shared__ float shared_max[128];
    __shared__ float shared_sum[128];

    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (tid < 128 && row < batch_size) {
        // Step 1: Initialize shared memory
        shared_max[tid] = -INFINITY;
        shared_sum[tid] = 0.0f;
        __syncthreads();

        // Step 2: Compute initial max_val for this thread's portion of the row
        float local_max = -INFINITY;
        for (int col = tid; col < features; col += 128) {
            float val = matmul_out[row * features + col] + bias[col];
            local_max = max(local_max, gelu_activation(val));
        }

        // Step 3: Block-wise reduction for max_val
        shared_max[tid] = local_max;
        __syncthreads();

        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                shared_max[tid] = max(shared_max[tid], shared_max[tid + s]);
            }
            __syncthreads();
        }

        float row_max = shared_max[0];
        __syncthreads();

        // Step 4: Compute initial sum_exp for this thread's portion of the row
        float local_sum = 0.0f;
        for (int col = tid; col < features; col += 128) {
            float val = matmul_out[row * features + col] + bias[col];
            float gelu_val = gelu_activation(val);
            local_sum += exp(gelu_val - row_max);
        }

        // Step 5: Block-wise reduction for sum_exp
        shared_sum[tid] = local_sum;
        __syncthreads();

        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                shared_sum[tid] = shared_sum[tid] + shared_sum[tid + s];
            }
            __syncthreads();
        }

        float row_sum = shared_sum[0];
        float inv_row_sum = 1.0f / row_sum;

        // Step 6: Compute output for this thread's portion of the row
        for (int col = tid; col < features; col += 128) {
            float val = matmul_out[row * features + col] + bias[col];
            float gelu_val = gelu_activation(val);
            float exp_val = exp(gelu_val - row_max);
            output[row * features + col] = exp_val * inv_row_sum;
        }
    }
}

extern "C" void fused_bias_gelu_softmax_launcher(float* output, const float* matmul_out, const float* bias, int batch_size, int features, cudaStream_t stream) {
    fused_bias_gelu_softmax_kernel<<<batch_size, 128, 0, stream>>>(output, matmul_out, bias, batch_size, features);
}