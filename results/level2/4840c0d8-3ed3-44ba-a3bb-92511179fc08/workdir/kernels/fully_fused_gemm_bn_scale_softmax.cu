#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_bias_bn_scale_softmax_kernel(
    const float* gemm_out,  // Output of matrix multiplication (without bias)
    const float* gemm_bias,
    const float* bn_weight,
    const float* bn_bias,
    const float* running_mean,
    const float* running_var,
    const float* scale,
    const float eps,
    float* output) {
    int idx = blockIdx.x;  // Each block processes one sample in the batch (1024 blocks)
    int tid = threadIdx.x;
    int features = 8192;
    int block_size = 128;

    __shared__ float sm_max_val[128];
    __shared__ float sm_sum_exp[128];

    // Step 1: Calculate normalized values and find maximum per block
    float max_val = -INFINITY;
    for (int j = tid; j < features; j += block_size) {
        int linear_idx = idx * features + j;
        float x_val = gemm_out[linear_idx] + gemm_bias[j];
        
        // BatchNorm calculation
        float inv_std = rsqrt(running_var[j] + eps);
        float gamma = bn_weight[j];
        float beta = bn_bias[j];
        float mean = running_mean[j];
        
        float normalized_val = gamma * (x_val - mean) * inv_std + beta;
        normalized_val *= *scale;
        
        if (normalized_val > max_val) {
            max_val = normalized_val;
        }
    }

    // Block-wise reduction for max_val
    sm_max_val[tid] = max_val;
    __syncthreads();

    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sm_max_val[tid] = max(sm_max_val[tid], sm_max_val[tid + s]);
        }
        __syncthreads();
    }

    max_val = sm_max_val[0];
    __syncthreads();

    // Step 2: Calculate sum of exponentials
    float sum_exp = 0.0f;
    for (int j = tid; j < features; j += block_size) {
        int linear_idx = idx * features + j;
        float x_val = gemm_out[linear_idx] + gemm_bias[j];
        
        float inv_std = rsqrt(running_var[j] + eps);
        float gamma = bn_weight[j];
        float beta = bn_bias[j];
        float mean = running_mean[j];
        
        float normalized_val = gamma * (x_val - mean) * inv_std + beta;
        normalized_val *= *scale;
        
        sum_exp += exp(normalized_val - max_val);
    }

    // Block-wise reduction for sum_exp
    sm_sum_exp[tid] = sum_exp;
    __syncthreads();

    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sm_sum_exp[tid] += sm_sum_exp[tid + s];
        }
        __syncthreads();
    }

    sum_exp = sm_sum_exp[0];
    __syncthreads();

    // Step 3: Calculate softmax for each feature
    for (int j = tid; j < features; j += block_size) {
        int linear_idx = idx * features + j;
        float x_val = gemm_out[linear_idx] + gemm_bias[j];
        
        float inv_std = rsqrt(running_var[j] + eps);
        float gamma = bn_weight[j];
        float beta = bn_bias[j];
        float mean = running_mean[j];
        
        float normalized_val = gamma * (x_val - mean) * inv_std + beta;
        normalized_val *= *scale;
        
        float softmax_val = exp(normalized_val - max_val) / sum_exp;
        output[linear_idx] = softmax_val;
    }
}

extern "C" void fully_fused_gemm_bn_scale_softmax_launcher(
    const float* gemm_out,  // Output of matrix multiplication (without bias)
    const float* gemm_bias,
    const float* bn_weight,
    const float* bn_bias,
    const float* running_mean,
    const float* running_var,
    const float* scale,
    const float eps,
    float* output,
    cudaStream_t stream) {
    int batch_size = 1024;
    int block_size = 128;
    
    fused_bias_bn_scale_softmax_kernel<<<batch_size, block_size, 2 * block_size * sizeof(float), stream>>>(
        gemm_out, gemm_bias, bn_weight, bn_bias, running_mean, running_var, scale, eps, output
    );
}
