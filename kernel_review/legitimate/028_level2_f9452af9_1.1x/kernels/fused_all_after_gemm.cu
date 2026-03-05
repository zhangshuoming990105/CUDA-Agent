#include <cuda_runtime.h>

__device__ __forceinline__ float mish_activation(float x) {
    float exp_val = exp(x);
    float log_val = log1pf(exp_val);  // log1p is log(1 + x)
    float tanh_val = tanh(log_val);
    return x * tanh_val;
}

__global__ void fused_all_after_gemm_kernel(float* output, const float* input, const float* gemm_bias,
                                            const float* extra_bias, const float* gn_gamma, const float* gn_beta) {
    __shared__ float sum_val[128];
    __shared__ float sq_sum_val[128];
    
    int idx = threadIdx.x;
    int block = blockIdx.x;
    
    int batch_size = 1024;
    int features = 8192;
    int num_groups = 256;
    int group_size = features / num_groups;
    
    int batch = block / num_groups;
    int group = block % num_groups;
    
    float sum = 0.0f;
    float sq_sum = 0.0f;
    
    // Step 1: Compute all operations for this block's group and accumulate sum/sq_sum
    for (int i = idx; i < group_size; i += 128) {
        int feature = group * group_size + i;
        int linear_idx = batch * features + feature;
        
        float x_val = input[linear_idx];  // This is the output of the linear layer (matmul without bias)
        x_val += gemm_bias[feature];      // First bias (from linear layer)
        x_val += extra_bias[feature];     // Second bias
        
        // Hardtanh and Mish
        x_val = max(-1.0f, min(1.0f, x_val));
        float exp_val = exp(x_val);
        float log_val = log1pf(exp_val);
        float tanh_val = tanh(log_val);
        x_val *= tanh_val;
        
        // Accumulate for mean and variance
        sum += x_val;
        sq_sum += x_val * x_val;
    }
    
    sum_val[idx] = sum;
    sq_sum_val[idx] = sq_sum;
    __syncthreads();
    
    // Step 2: Reduce sum and sq_sum across threads in the block
    for (int i = 64; i > 0; i >>= 1) {
        if (idx < i) {
            sum_val[idx] += sum_val[idx + i];
            sq_sum_val[idx] += sq_sum_val[idx + i];
        }
        __syncthreads();
    }
    
    float inv_n = 1.0f / group_size;
    float mean = sum_val[0] * inv_n;
    float var = (sq_sum_val[0] * inv_n - mean * mean);
    float inv_std = rsqrt(var + 1e-5f);
    __syncthreads();
    
    // Step 3: Normalize each element in the group
    for (int i = idx; i < group_size; i += 128) {
        int feature = group * group_size + i;
        int linear_idx = batch * features + feature;
        
        float x_val = input[linear_idx];
        x_val += gemm_bias[feature];
        x_val += extra_bias[feature];
        
        x_val = max(-1.0f, min(1.0f, x_val));
        float exp_val = exp(x_val);
        float log_val = log1pf(exp_val);
        float tanh_val = tanh(log_val);
        x_val *= tanh_val;
        
        float normalized_val = gn_gamma[feature] * (x_val - mean) * inv_std + gn_beta[feature];
        output[linear_idx] = normalized_val;
    }
}

extern "C" void fused_all_after_gemm_launcher(float* output, const float* input, const float* gemm_bias,
                                              const float* extra_bias, const float* gn_gamma, const float* gn_beta) {
    int blocks = 1024 * 256;  // batch_size * num_groups
    fused_all_after_gemm_kernel<<<blocks, 128>>>(output, input, gemm_bias, extra_bias, gn_gamma, gn_beta);
}
