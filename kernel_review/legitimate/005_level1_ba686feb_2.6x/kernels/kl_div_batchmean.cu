#include <cuda_runtime.h>

__global__ void kl_div_batchmean_kernel(float* block_sums, const float* predictions, const float* targets) {
    const int block_size = 1024;
    __shared__ float sum_block[1024];
    
    int idx = threadIdx.x;
    sum_block[idx] = 0.0f;
    
    const int num_blocks = 1024;
    const int64_t total_elements = 16384LL * 16384LL;
    
    __syncthreads();
    
    // Step 1: Read data and accumulate partial sums in blocks
    for (int64_t i = idx + block_size * blockIdx.x; i < total_elements; i += block_size * num_blocks) {
        float p = predictions[i];
        float t = targets[i];
        
        float log_p = log(p);
        float log_t = log(t);
        
        sum_block[idx] += t * (log_t - log_p);
    }
    
    __syncthreads();
    
    // Step 2: Reduce sum within each block
    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (idx < s) {
            sum_block[idx] += sum_block[idx + s];
        }
        __syncthreads();
    }
    
    // Write block sums to output
    if (idx == 0) {
        block_sums[blockIdx.x] = sum_block[0];
    }
}

__global__ void reduce_block_sums_kernel(float* output, const float* block_sums) {
    const int block_size = 1024;
    __shared__ float sum_block[1024];
    
    int idx = threadIdx.x;
    sum_block[idx] = 0.0f;
    
    __syncthreads();
    
    // Read block sums
    if (idx < 1024) {
        sum_block[idx] = block_sums[idx];
    } else {
        sum_block[idx] = 0.0f;
    }
    
    __syncthreads();
    
    // Reduce sum within block
    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (idx < s) {
            sum_block[idx] += sum_block[idx + s];
        }
        __syncthreads();
    }
    
    // Write total sum with batchmean
    if (idx == 0) {
        const float inv_batch_size = 1.0f / 16384.0f;
        *output = sum_block[0] * inv_batch_size;
    }
}

extern "C" void kl_div_batchmean_launcher(float* output, const float* predictions, const float* targets, cudaStream_t stream) {
    float* block_sums;
    cudaMalloc(&block_sums, 1024 * sizeof(float));
    
    kl_div_batchmean_kernel<<<1024, 1024, 0, stream>>>(block_sums, predictions, targets);
    reduce_block_sums_kernel<<<1, 1024, 0, stream>>>(output, block_sums);
    
    cudaFree(block_sums);
}
