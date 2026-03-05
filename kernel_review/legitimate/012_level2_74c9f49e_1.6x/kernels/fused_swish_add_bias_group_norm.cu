#include <cuda_runtime.h>

__device__ __forceinline__ float sigmoid_func(float x) {
    return 1.0f / (1.0f + exp(-x));
}

__global__ void fused_swish_add_bias_group_norm_kernel(float* output, const float* input, const float* bias1, const float* gn_weight, const float* gn_bias, int batch_size, int out_features, int num_groups) {
    __shared__ float sum[128];
    __shared__ float sum_sq[128];
    
    int idx = threadIdx.x;
    int block_idx = blockIdx.x;
    
    int batch = block_idx / num_groups;
    int group = block_idx % num_groups;
    
    int group_size = out_features / num_groups;
    int start = batch * out_features + group * group_size;
    int end = start + group_size;
    
    sum[idx] = 0.0f;
    sum_sq[idx] = 0.0f;
    __syncthreads();
    
    // Step 1: Compute sum and sum_sq for the group
    for (int i = start + idx; i < end; i += 128) {
        float val = input[i];
        float swish_val = val * sigmoid_func(val);
        float bias_val = swish_val + bias1[i % out_features];
        
        sum[idx] += bias_val;
        sum_sq[idx] += bias_val * bias_val;
    }
    __syncthreads();
    
    // Step 2: Reduce sum and sum_sq within the block
    for (int s = 64; s > 0; s >>= 1) {
        if (idx < s) {
            sum[idx] += sum[idx + s];
            sum_sq[idx] += sum_sq[idx + s];
        }
        __syncthreads();
    }
    
    // Step 3: Compute mean, var, inv_std for the group
    float mean = sum[0] / group_size;
    float var = (sum_sq[0] / group_size) - mean * mean;
    float inv_std = rsqrt(var + 1e-05f);
    
    // Step 4: Normalize each element in the group
    for (int i = start + idx; i < end; i += 128) {
        int feature = i % out_features;
        float val = input[i];
        float swish_val = val * sigmoid_func(val);
        float bias_val = swish_val + bias1[feature];
        
        float gamma = gn_weight[feature];
        float beta = gn_bias[feature];
        
        output[i] = gamma * (bias_val - mean) * inv_std + beta;
    }
}

extern "C" void fused_swish_add_bias_group_norm_launcher(float* output, const float* input, const float* bias1, const float* gn_weight, const float* gn_bias, int batch_size, int out_features, int num_groups, cudaStream_t stream) {
    int blocks = batch_size * num_groups;
    fused_swish_add_bias_group_norm_kernel<<<blocks, 128, 0, stream>>>(output, input, bias1, gn_weight, gn_bias, batch_size, out_features, num_groups);
}
