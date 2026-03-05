#include <cuda_runtime.h>

// Implement sigmoid for device
__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

__global__ void fused_bias_groupnorm_swish_kernel(
    const float* x,
    const float* gemm_bias,
    const float* gn_weight,
    const float* gn_bias,
    const float* multiply_weight,
    float* output) {
    
    const int batch_size = 1024;
    const int features = 8192;
    const int num_groups = 256;
    
    const int group_size = features / num_groups; // 32
    
    int tid = threadIdx.x;
    int block = blockIdx.x;
    
    // Each block processes one group from one batch
    int batch = block / num_groups;
    int group = block % num_groups;
    int start_feature = group * group_size;
    
    __shared__ float sum_shared[32];
    __shared__ float sum_sq_shared[32];
    
    sum_shared[tid] = 0.0f;
    sum_sq_shared[tid] = 0.0f;
    __syncthreads();
    
    // Step 1: Calculate sum and sum_sq for the group using 32 threads
    if (tid < 32) {
        float sum_val = 0.0f;
        float sum_sq_val = 0.0f;
        
        // Each thread processes one feature in the group
        int feature = start_feature + tid;
        int idx = batch * features + feature;
        
        // Apply GEMM bias first
        float val = x[idx] + gemm_bias[feature];
        
        sum_val += val;
        sum_sq_val += val * val;
        
        sum_shared[tid] = sum_val;
        sum_sq_shared[tid] = sum_sq_val;
        __syncthreads();
        
        // Reduce sum and sum_sq across threads in the block
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                sum_shared[tid] += sum_shared[tid + s];
                sum_sq_shared[tid] += sum_sq_shared[tid + s];
            }
            __syncthreads();
        }
    }
    __syncthreads();
    
    // Step 2: Calculate mean and variance (all threads in the block can use these)
    float mean, var, inv_std;
    if (tid < 32) {
        float inv_size = 1.0f / group_size;
        mean = sum_shared[0] * inv_size;
        var = (sum_sq_shared[0] * inv_size - mean * mean);
        inv_std = rsqrt(var + 1e-05f);
    }
    __syncthreads();
    if (tid < 32) {
        sum_shared[tid] = mean; // Use shared memory to broadcast mean
        sum_sq_shared[tid] = inv_std; // Use shared memory to broadcast inv_std
    }
    __syncthreads();
    if (tid < 32) {
        mean = sum_shared[0];
        inv_std = sum_sq_shared[0];
    }
    __syncthreads();
    
    // Step 3: Normalize, apply linear transformation, swish, multiply weight, swish
    if (tid < 32) {
        int feature = start_feature + tid;
        int idx = batch * features + feature;
        
        // Apply GEMM bias
        float val = x[idx] + gemm_bias[feature];
        
        float gamma = gn_weight[feature];
        float beta = gn_bias[feature];
        float w = multiply_weight[feature];
        
        // Normalize
        float normalized_val = gamma * (val - mean) * inv_std + beta;
        
        // First swish: x * sigmoid(x)
        float sig1 = sigmoid(normalized_val);
        float swish1 = normalized_val * sig1;
        
        // Multiply with multiply_weight
        float multiplied = swish1 * w;
        
        // Second swish
        float sig2 = sigmoid(multiplied);
        float swish2 = multiplied * sig2;
        
        // Write to output
        output[idx] = swish2;
    }
}

extern "C" void fused_bias_groupnorm_swish_launcher(
    const float* x,
    const float* gemm_bias,
    const float* gn_weight,
    const float* gn_bias,
    const float* multiply_weight,
    float* output,
    cudaStream_t stream) {
    
    const int batch_size = 1024;
    const int num_groups = 256;
    
    const int blocks = batch_size * num_groups; // Each block processes one group per batch
    const int threads_per_block = 32; // Each block uses 32 threads
    
    fused_bias_groupnorm_swish_kernel<<<blocks, threads_per_block, 0, stream>>>(
        x, gemm_bias, gn_weight, gn_bias, multiply_weight, output);
}
