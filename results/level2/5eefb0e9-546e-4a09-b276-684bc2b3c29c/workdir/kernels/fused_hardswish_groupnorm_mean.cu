
#include <cuda_runtime.h>

__device__ __forceinline__ float hardswish_activation(float x) {
    const float relu6_val = min(max(x + 3.0f, 0.0f), 6.0f);
    return x * relu6_val / 6.0f;
}

__global__ void fused_hardswish_groupnorm_mean_kernel(
    float* output,
    const float* input,
    const float* gamma,
    const float* beta,
    int num_groups,
    float eps) {
    
    const int block_size = 512;
    __shared__ float sum_smem[4][512]; // 4 groups, 512 elements
    __shared__ float sum_sq_smem[4][512];
    
    int tid = threadIdx.x;
    int sample = blockIdx.x;
    
    int batch_size = 1024;
    int channels = 16;
    int spatial_dims = 13 * 29 * 29;
    int num_channels_in_group = channels / num_groups;
    int total_elements_in_group = num_channels_in_group * spatial_dims;
    
    // Step 1: Initialize shared memory
    for (int g = 0; g < num_groups; g++) {
        sum_smem[g][tid] = 0.0f;
        sum_sq_smem[g][tid] = 0.0f;
    }
    __syncthreads();
    
    // Step 2: Compute partial sums for each group using grid-stride loop
    for (int g = 0; g < num_groups; g++) {
        int start_channel = g * num_channels_in_group;
        int end_channel = start_channel + num_channels_in_group;
        
        float partial_sum = 0.0f;
        float partial_sum_sq = 0.0f;
        
        for (int i = tid; i < total_elements_in_group; i += block_size) {
            int c = start_channel + (i / spatial_dims);
            int s = i % spatial_dims;
            int linear_idx = sample * channels * spatial_dims + c * spatial_dims + s;
            
            float val = input[linear_idx];
            
            // Apply HardSwish
            val = hardswish_activation(val);
            
            partial_sum += val;
            partial_sum_sq += val * val;
        }
        
        sum_smem[g][tid] = partial_sum;
        sum_sq_smem[g][tid] = partial_sum_sq;
    }
    __syncthreads();
    
    // Step 3: Reduce within block
    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (int g = 0; g < num_groups; g++) {
                sum_smem[g][tid] += sum_smem[g][tid + s];
                sum_sq_smem[g][tid] += sum_sq_smem[g][tid + s];
            }
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        float mean_per_group[4];
        float var_per_group[4];
        float inv_std_per_group[4];
        
        for (int g = 0; g < num_groups; g++) {
            float sum_val = sum_smem[g][0];
            float sum_sq_val = sum_sq_smem[g][0];
            
            mean_per_group[g] = sum_val / total_elements_in_group;
            var_per_group[g] = (sum_sq_val / total_elements_in_group) - mean_per_group[g] * mean_per_group[g];
            inv_std_per_group[g] = rsqrt(var_per_group[g] + eps);
            
            // Store for use in next phase
            sum_smem[g][0] = mean_per_group[g];
            sum_smem[g][1] = inv_std_per_group[g];
        }
    }
    __syncthreads();
    
    // Broadcast mean and inv_std to all threads in the block
    float mean_per_group_broad[4];
    float inv_std_per_group_broad[4];
    
    if (tid == 0) {
        for (int g = 0; g < num_groups; g++) {
            mean_per_group_broad[g] = sum_smem[g][0];
            inv_std_per_group_broad[g] = sum_smem[g][1];
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int g = 0; g < num_groups; g++) {
            sum_smem[g][0] = mean_per_group_broad[g];
            sum_smem[g][1] = inv_std_per_group_broad[g];
        }
    }
    __syncthreads();
    
    float mean_val[4];
    float inv_std_val[4];
    
    for (int g = 0; g < num_groups; g++) {
        mean_val[g] = sum_smem[g][0];
        inv_std_val[g] = sum_smem[g][1];
    }
    __syncthreads();
    
    // Step 4: Compute normalized values and accumulate channel means
    __shared__ float channel_sum_smem[16][512];
    
    for (int c = 0; c < channels; c++) {
        channel_sum_smem[c][tid] = 0.0f;
    }
    __syncthreads();
    
    for (int c = 0; c < channels; c++) {
        float partial_channel_sum = 0.0f;
        
        for (int s = tid; s < spatial_dims; s += block_size) {
            int linear_idx = sample * channels * spatial_dims + c * spatial_dims + s;
            float val = input[linear_idx];
            
            // Apply HardSwish
            val = hardswish_activation(val);
            
            // Normalize
            int group = c / num_channels_in_group;
            float gamma_c = gamma[c];
            float beta_c = beta[c];
            float mean = mean_val[group];
            float inv_std = inv_std_val[group];
            
            val = gamma_c * (val - mean) * inv_std + beta_c;
            
            partial_channel_sum += val;
        }
        
        channel_sum_smem[c][tid] = partial_channel_sum;
    }
    __syncthreads();
    
    // Reduce channel sums
    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (int c = 0; c < channels; c++) {
                channel_sum_smem[c][tid] += channel_sum_smem[c][tid + s];
            }
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        for (int c = 0; c < channels; c++) {
            float mean_val = channel_sum_smem[c][0] / spatial_dims;
            output[sample * channels + c] = mean_val;
        }
    }
}

extern "C" void fused_hardswish_groupnorm_mean_launcher(
    float* output,
    const float* input,
    const float* gamma,
    const float* beta,
    int num_groups,
    float eps) {
    
    int blocks = 1024; // Each block processes one sample
    fused_hardswish_groupnorm_mean_kernel<<<blocks, 512>>>(output, input, gamma, beta, num_groups, eps);
}
