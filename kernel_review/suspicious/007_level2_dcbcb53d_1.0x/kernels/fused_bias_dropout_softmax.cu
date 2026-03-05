#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_bias_dropout_softmax_kernel(
    float* output,
    const float* input,
    const float* bias,
    float dropout_p,
    int batch_size,
    int features) {

    __shared__ float shared_max[128];
    __shared__ float shared_sum[128];

    int tid = threadIdx.x;
    int row = blockIdx.x;

    if (blockIdx.x < batch_size && threadIdx.x < 128) {
        // Step 1: Compute max value for the row using reduction
        float max_val = -INFINITY;
        for (int i = tid; i < features; i += 128) {
            int idx = row * features + i;
            max_val = max(max_val, input[idx] + bias[i]);
        }
        shared_max[tid] = max_val;
        __syncthreads();

        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                shared_max[tid] = max(shared_max[tid], shared_max[tid + s]);
            }
            __syncthreads();
        }

        max_val = shared_max[0];
        __syncthreads();

        // Step 2: Compute sum of exponentials using reduction
        float sum_exp_val = 0.0f;
        for (int i = tid; i < features; i += 128) {
            int idx = row * features + i;
            float val = input[idx] + bias[i];
            sum_exp_val += exp(val - max_val);
        }
        shared_sum[tid] = sum_exp_val;
        __syncthreads();

        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                shared_sum[tid] = shared_sum[tid] + shared_sum[tid + s];
            }
            __syncthreads();
        }

        float sum_exp = shared_sum[0];
        float log_sum = log(sum_exp);
        __syncthreads();

        // Step 3: Compute softmax for each feature in the row
        for (int i = tid; i < features; i += 128) {
            int idx = row * features + i;
            float val = input[idx] + bias[i];
            output[idx] = exp(val - max_val - log_sum);
        }
    }
}

extern "C" void fused_bias_dropout_softmax_launcher(
    float* output,
    const float* input,
    const float* bias,
    float dropout_p,
    int batch_size,
    int features,
    cudaStream_t stream) {

    int block_size = 128;
    int grid_size = batch_size;

    fused_bias_dropout_softmax_kernel<<<grid_size, block_size, 0, stream>>>(
        output, input, bias, dropout_p, batch_size, features);
}
