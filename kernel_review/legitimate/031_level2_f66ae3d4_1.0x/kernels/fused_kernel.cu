
#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float mish(float x) {
    float exp_val = exp(x);
    float log_val = log1pf(exp_val);
    float tanh_val = tanh(log_val);
    return x * tanh_val;
}

__global__ void fused_kernel(float* output, const float* linear_out) {
    __shared__ float shared_max[128];
    __shared__ float shared_sum[128];
    
    int idx = blockIdx.x; // Each block processes one sample (1024 blocks)
    int tid = threadIdx.x;
    
    int start = idx * 8192;
    float max_val = -INFINITY;
    float sum_val = 0.0f;
    
    // Step 1: Each thread processes multiple elements
    for (int i = tid; i < 8192; i += 128) {
        float val = linear_out[start + i] * 4.0f;
        val = min(max(val, -10.0f), 10.0f);
        if (val > max_val) {
            max_val = val;
        }
    }
    
    // Step 2: Reduce max_val across threads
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
    
    // Step 3: Compute sum with max_val subtraction for numerical stability
    for (int i = tid; i < 8192; i += 128) {
        float val = linear_out[start + i] * 4.0f;
        val = min(max(val, -10.0f), 10.0f);
        sum_val += exp(val - max_val);
    }
    
    // Step 4: Reduce sum across threads
    shared_sum[tid] = sum_val;
    __syncthreads();
    
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] = shared_sum[tid] + shared_sum[tid + s];
        }
        __syncthreads();
    }
    
    sum_val = shared_sum[0];
    __syncthreads();
    
    // Step 5: Compute logsumexp and mish
    if (tid == 0) {
        float logsum = log(sum_val) + max_val;
        float mish_val = mish(logsum);
        output[idx] = logsum * mish_val;
    }
}

extern "C" void fused_kernel_launcher(float* output, const float* linear_out, cudaStream_t stream) {
    fused_kernel<<<1024, 128, 0, stream>>>(output, linear_out);
}
