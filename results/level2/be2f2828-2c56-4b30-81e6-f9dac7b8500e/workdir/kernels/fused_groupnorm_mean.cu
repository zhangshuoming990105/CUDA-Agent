#include <cuda_runtime.h>
#include <cmath>
#include <vector_types.h>

__global__ void fused_groupnorm_mean_kernel(float* output, const float* input, 
                                             const float* gn_mean, const float* gn_var,
                                             const float* gn_gamma, const float* gn_beta,
                                             int batch_size, int channels, 
                                             int D, int H, int W, int num_groups) {
    __shared__ float sum_block[1024];
    
    int idx = blockIdx.x;  // Each block processes one sample
    int tid = threadIdx.x;
    
    if (idx < batch_size && tid < 1024) {
        float sum = 0.0f;
        int sample = idx;
        
        int base_input = sample * channels * D * H * W;
        int elements_to_process = channels * D * H * W;
        int elements_to_process_float4 = elements_to_process / 4;
        
        // Step 1: Calculate local sum using grid-stride loop with float4 loads
        for (int i = tid; i < elements_to_process_float4; i += 1024) {
            float4 val4 = *reinterpret_cast<const float4*>(&input[base_input + i * 4]);
            
            // Process each float in the vector
            for (int j = 0; j < 4; j++) {
                float val = val4.x;
                if (j == 1) val = val4.y;
                else if (j == 2) val = val4.z;
                else if (j == 3) val = val4.w;
                
                int linear_idx = i * 4 + j;
                int c = (linear_idx / (D * H * W)) % channels;
                int g = (c * num_groups) / channels;
                
                float gamma = gn_gamma[c];
                float beta = gn_beta[c];
                float mean = gn_mean[sample * num_groups + g];
                float var = gn_var[sample * num_groups + g];
                float inv_std = rsqrt(var + 1e-05f);
                
                float normalized_val = gamma * (val - mean) * inv_std + beta;
                sum += normalized_val;
            }
        }
        
        // Step 2: Process remaining elements
        for (int i = elements_to_process_float4 * 4 + tid; i < elements_to_process; i += 1024) {
            float val = input[base_input + i];
            
            int c = (i / (D * H * W)) % channels;
            int g = (c * num_groups) / channels;
            
            float gamma = gn_gamma[c];
            float beta = gn_beta[c];
            float mean = gn_mean[sample * num_groups + g];
            float var = gn_var[sample * num_groups + g];
            float inv_std = rsqrt(var + 1e-05f);
            
            float normalized_val = gamma * (val - mean) * inv_std + beta;
            sum += normalized_val;
        }
        
        // Step 3: Initialize shared memory
        sum_block[tid] = sum;
        __syncthreads();
        
        // Step 4: Reduce sum across threads in block
        for (int s = 512; s > 0; s >>= 1) {
            if (tid < s) {
                sum_block[tid] += sum_block[tid + s];
            }
            __syncthreads();
        }
        
        // Step 5: Compute mean and write output
        if (tid == 0) {
            output[idx] = sum_block[0] / static_cast<float>(elements_to_process);
        }
    }
}

__global__ void compute_groupnorm_stats_kernel(float* mean, float* var, const float* input,
                                                int batch_size, int channels, 
                                                int D, int H, int W, int num_groups) {
    int block_idx = blockIdx.x;
    int thread_idx = threadIdx.x;

    // Each block processes one sample and one group
    int samples = batch_size;
    int blocks_per_sample = num_groups;
    
    if (block_idx < samples * blocks_per_sample) {
        int sample = block_idx / blocks_per_sample;
        int group = block_idx % blocks_per_sample;
        
        int group_channels = channels / num_groups;
        int group_size = group_channels * D * H * W;
        int start_channel = group * group_channels;
        int start = sample * channels * D * H * W + start_channel * D * H * W;
        
        __shared__ float sum[1024];
        __shared__ float sum_sq[1024];
        
        sum[thread_idx] = 0.0f;
        sum_sq[thread_idx] = 0.0f;
        __syncthreads();
        
        int group_size_float4 = group_size / 4;
        
        // Step 1: Calculate local sum and sum_sq with float4 loads
        for (int i = thread_idx; i < group_size_float4; i += 1024) {
            float4 val4 = *reinterpret_cast<const float4*>(&input[start + i * 4]);
            sum[thread_idx] += val4.x + val4.y + val4.z + val4.w;
            sum_sq[thread_idx] += val4.x * val4.x + val4.y * val4.y + val4.z * val4.z + val4.w * val4.w;
        }
        __syncthreads();
        
        // Step 2: Process remaining elements
        for (int i = group_size_float4 * 4 + thread_idx; i < group_size; i += 1024) {
            float val = input[start + i];
            sum[thread_idx] += val;
            sum_sq[thread_idx] += val * val;
        }
        __syncthreads();
        
        // Step 3: Reduce sum and sum_sq across threads in block
        for (int s = 512; s > 0; s >>= 1) {
            if (thread_idx < s) {
                sum[thread_idx] += sum[thread_idx + s];
                sum_sq[thread_idx] += sum_sq[thread_idx + s];
            }
            __syncthreads();
        }
        
        if (thread_idx == 0) {
            float m = sum[0] / static_cast<float>(group_size);
            float v = (sum_sq[0] / static_cast<float>(group_size)) - m * m;
            mean[block_idx] = m;
            var[block_idx] = v;
        }
    }
}

extern "C" void fused_groupnorm_mean_launcher(float* output, const float* input, 
                                               const float* gn_gamma, const float* gn_beta,
                                               int batch_size, int channels, 
                                               int D, int H, int W, int num_groups,
                                               cudaStream_t stream) {
    // Step 1: Compute GroupNorm stats (mean and var)
    int blocks_stats = batch_size * num_groups;
    float* mean;
    float* var;
    cudaMalloc(&mean, blocks_stats * sizeof(float));
    cudaMalloc(&var, blocks_stats * sizeof(float));
    
    compute_groupnorm_stats_kernel<<<blocks_stats, 1024, 0, stream>>>(
        mean, var, input, batch_size, channels, D, H, W, num_groups
    );
    
    // Step 2: Compute fused GroupNorm + mean reduction
    int blocks_fused = batch_size;
    fused_groupnorm_mean_kernel<<<blocks_fused, 1024, 0, stream>>>(
        output, input, mean, var, gn_gamma, gn_beta, batch_size, channels, D, H, W, num_groups
    );
    
    // Step 3: Clean up temporary memory
    cudaFree(mean);
    cudaFree(var);
}
