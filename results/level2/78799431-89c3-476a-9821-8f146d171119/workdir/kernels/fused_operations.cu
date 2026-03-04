#include <cuda_runtime.h>

__device__ __forceinline__ float gelu_activation(float x) {
    const float cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
    return x * cdf;
}

__global__ void compute_means_with_bias_parallel_kernel(float* means, const float* x_gemm, 
                                                       const float* bias, const float* subtract_param) {
    const int block_size = 1024;
    __shared__ float smem[1024];
    
    int tid = threadIdx.x;
    int block_idx = blockIdx.x;
    
    // Each block processes one row (2048 blocks total)
    if (block_idx < 2048) {
        float sum = 0.0f;
        int row_start = block_idx * 8192;
        
        // Step 1: Each thread processes chunks of 1024 elements
        for (int i = tid; i < 8192; i += 1024) {
            float val = x_gemm[row_start + i] + bias[i] - subtract_param[i];
            sum += val;
        }
        
        // Step 2: Reduce sum within the block using shared memory
        smem[tid] = sum;
        __syncthreads();
        
        for (int s = block_size / 2; s > 0; s >>= 1) {
            if (tid < s) {
                smem[tid] += smem[tid + s];
            }
            __syncthreads();
        }
        
        // Step 3: Write the mean
        if (tid == 0) {
            means[block_idx] = smem[0] / 8192.0f;
        }
    }
}

__global__ void apply_fused_operations_vectorized_kernel(float* output, const float* means, const float* x_orig) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    
    while (idx < 2048 * 8192 / 4) {  // Vectorize 4 elements at a time
        int linear_idx = idx * 4;
        int row = linear_idx / 8192;
        
        // Get 4 consecutive elements from x_orig
        float4 orig = reinterpret_cast<float4*>(const_cast<float*>(x_orig))[idx];
        
        // Compute gelu_val once per row
        float logsumexp_val = means[row];
        float gelu_val = gelu_activation(logsumexp_val);
        
        // Add gelu_val to all 4 elements
        float4 res;
        res.x = orig.x + gelu_val;
        res.y = orig.y + gelu_val;
        res.z = orig.z + gelu_val;
        res.w = orig.w + gelu_val;
        
        // Write the result
        reinterpret_cast<float4*>(output)[idx] = res;
        idx += 128 * gridDim.x;
    }
}

extern "C" void fused_operations_launcher(float* output, const float* x_gemm, const float* bias, 
                                          const float* subtract_param, const float* x_orig) {
    // Step 1: Compute all means using parallel reduction (including bias add)
    float* means;
    cudaMalloc(&means, 2048 * sizeof(float));
    compute_means_with_bias_parallel_kernel<<<2048, 1024>>>(means, x_gemm, bias, subtract_param);
    
    // Step 2: Apply fused operations using vectorization
    int blocks = (2048 * 8192 / 4 + 128 - 1) / 128;
    apply_fused_operations_vectorized_kernel<<<blocks, 128>>>(output, means, x_orig);
    
    // Free intermediate means
    cudaFree(means);
}
