#include <cuda_runtime.h>
#include <cmath>

__global__ void log_softmax_kernel_optimized(const float* x, float* output) {
    int idx = blockIdx.x; // Each block processes one row (4096 blocks)
    int tid = threadIdx.x;

    const float* row = x + idx * 393216;
    float* out_row = output + idx * 393216;

    float max_val = -INFINITY;

    // Step 1: Load multiple elements at once for better bandwidth utilization
    for (int i = tid * 4; i < 393216; i += 1024 * 4) {
        float4 vec = reinterpret_cast<const float4*>(row)[i / 4];
        max_val = max(max_val, vec.x);
        max_val = max(max_val, vec.y);
        max_val = max(max_val, vec.z);
        max_val = max(max_val, vec.w);
    }

    // Block-wise reduction for max using shared memory
    __shared__ float smax[1024];
    smax[tid] = max_val;
    __syncthreads();

    for (int s = 512; s > 0; s >>= 1) {
        if (tid < s) {
            smax[tid] = max(smax[tid], smax[tid + s]);
        }
        __syncthreads();
    }

    max_val = smax[0];

    // Step 2: Compute sum of exponentials using vector operations
    float sum_val = 0.0f;
    for (int i = tid * 4; i < 393216; i += 1024 * 4) {
        float4 vec = reinterpret_cast<const float4*>(row)[i / 4];
        float4 exp_val;
        exp_val.x = exp(vec.x - max_val);
        exp_val.y = exp(vec.y - max_val);
        exp_val.z = exp(vec.z - max_val);
        exp_val.w = exp(vec.w - max_val);
        sum_val += exp_val.x + exp_val.y + exp_val.z + exp_val.w;
    }

    // Block-wise reduction for sum
    __shared__ float ssum[1024];
    ssum[tid] = sum_val;
    __syncthreads();

    for (int s = 512; s > 0; s >>= 1) {
        if (tid < s) {
            ssum[tid] = ssum[tid] + ssum[tid + s];
        }
        __syncthreads();
    }

    sum_val = ssum[0];
    float log_sum = log(sum_val);

    // Step 3: Compute log_softmax using vector operations
    for (int i = tid * 4; i < 393216; i += 1024 * 4) {
        float4 vec = reinterpret_cast<const float4*>(row)[i / 4];
        float4 out_val;
        out_val.x = vec.x - max_val - log_sum;
        out_val.y = vec.y - max_val - log_sum;
        out_val.z = vec.z - max_val - log_sum;
        out_val.w = vec.w - max_val - log_sum;
        reinterpret_cast<float4*>(out_row)[i / 4] = out_val;
    }
}

extern "C" void log_softmax_launcher(
    const float* x,
    float* output,
    cudaStream_t stream
) {
    dim3 grid(4096);
    dim3 block(1024);

    log_softmax_kernel_optimized<<<grid, block, 0, stream>>>(x, output);
}