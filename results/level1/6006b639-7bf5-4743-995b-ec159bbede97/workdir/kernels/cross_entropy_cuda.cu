#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float block_reduce_max(float val, __shared__ float* smem, int block_size) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();

    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] = max(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }

    float res = smem[0];
    __syncthreads();
    smem[tid] = 0.0f;
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_sum(float val, __shared__ float* smem, int block_size) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();

    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        __syncthreads();
    }

    float res = smem[0];
    __syncthreads();
    smem[tid] = 0.0f;
    __syncthreads();
    return res;
}

__global__ void fused_cross_entropy_kernel(float* output, const float* logits, const long* targets) {
    const int block_size = 128;
    __shared__ float smem_max[128];
    __shared__ float smem_sum[128];

    int tid = threadIdx.x;
    int block_idx = blockIdx.x;

    // Each block processes one sample
    if (block_idx < 32768 && tid < block_size) {
        float max_val = -INFINITY;
        float sum_val = 0.0f;

        // Step 1: Compute max logit for this sample using vectorized loads
        for (int j = tid * 4; j < 4096; j += block_size * 4) {
            float4 vals = *(float4*)(logits + block_idx * 4096 + j);
            max_val = max(max_val, vals.x);
            max_val = max(max_val, vals.y);
            max_val = max(max_val, vals.z);
            max_val = max(max_val, vals.w);
        }

        // Reduce max within block
        max_val = block_reduce_max(max_val, smem_max, block_size);

        // Step 2: Compute sum of exponentials
        for (int j = tid * 4; j < 4096; j += block_size * 4) {
            float4 vals = *(float4*)(logits + block_idx * 4096 + j);
            sum_val += exp(vals.x - max_val);
            sum_val += exp(vals.y - max_val);
            sum_val += exp(vals.z - max_val);
            sum_val += exp(vals.w - max_val);
        }

        // Reduce sum within block
        sum_val = block_reduce_sum(sum_val, smem_sum, block_size);

        // Step 3: Compute log(sum) and loss
        if (tid == 0) {
            float log_sum = log(sum_val);
            long target = targets[block_idx];
            float logit_target = logits[block_idx * 4096 + target];
            float loss_val = -(logit_target - max_val - log_sum);
            output[block_idx] = loss_val;
        }
    }
}

__global__ void reduce_mean_kernel(float* output, const float* losses) {
    __shared__ float smem_sum[1024];

    int tid = threadIdx.x;
    float sum_val = 0.0f;

    // Step 1: Aggregate losses across block with vectorized loads
    for (int i = tid * 4; i < 32768; i += 1024 * 4) {
        float4 vals = *(float4*)(losses + i);
        sum_val += vals.x;
        sum_val += vals.y;
        sum_val += vals.z;
        sum_val += vals.w;
    }

    // Reduce sum within block
    smem_sum[tid] = sum_val;
    __syncthreads();

    for (int s = 1024 / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_sum[tid] = smem_sum[tid] + smem_sum[tid + s];
        }
        __syncthreads();
    }

    // Step 3: Compute mean and write output
    if (tid == 0) {
        *output = smem_sum[0] / 32768.0f;
    }
}

extern "C" void fused_cross_entropy_launcher(float* loss_output, float* temp_losses, const float* logits, const long* targets, cudaStream_t stream) {
    // Launch fused kernel for cross entropy
    int blocks = 32768; // One block per sample
    fused_cross_entropy_kernel<<<blocks, 128, 0, stream>>>(temp_losses, logits, targets);

    // Launch reduce kernel for mean
    reduce_mean_kernel<<<1, 1024, 0, stream>>>(loss_output, temp_losses);
}
