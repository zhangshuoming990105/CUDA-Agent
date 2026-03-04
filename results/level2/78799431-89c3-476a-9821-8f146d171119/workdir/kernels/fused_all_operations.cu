#include <cuda_runtime.h>

__device__ __forceinline__ float gelu_activation(float x) {
    const float cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
    return x * cdf;
}

__global__ void fused_all_operations_kernel(float* output, const float* x_gemm, const float* bias, 
                                            const float* subtract_param, const float* x_orig) {
    const int block_size = 1024;
    __shared__ float smem[1024];
    
    int tid = threadIdx.x;
    int block_idx = blockIdx.x;
    
    // Each block processes one row (2048 blocks total) for mean calculation
    // and then applies operations to all features in parallel
    if (block_idx < 2048) {
        float sum = 0.0f;
        int row_start = block_idx * 8192;
        
        // Step 1: Each thread processes chunks of 1024 elements for mean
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
        __syncthreads();
        
        // Step 3: Broadcast mean value to all threads in the block
        float mean_val = smem[0] / 8192.0f;
        __syncthreads();
        
        // Step 4: Compute gelu_val once per block
        float gelu_val = gelu_activation(mean_val);
        __syncthreads();
        
        // Step 5: All threads apply residual add to each feature using vectorization
        for (int i = tid; i < 8192 / 4; i += 1024) {  // Vectorize 4 elements at a time
            int orig_idx = block_idx * 8192 + i * 4;
            
            // Get 4 consecutive elements from x_orig
            float4 orig = reinterpret_cast<float4*>(const_cast<float*>(x_orig))[orig_idx / 4];
            
            // Add gelu_val to all 4 elements
            float4 res;
            res.x = orig.x + gelu_val;
            res.y = orig.y + gelu_val;
            res.z = orig.z + gelu_val;
            res.w = orig.w + gelu_val;
            
            // Write the result
            reinterpret_cast<float4*>(output)[orig_idx / 4] = res;
        }
    }
}

extern "C" void fused_all_operations_launcher(float* output, const float* x_gemm, const float* bias, 
                                             const float* subtract_param, const float* x_orig) {
    // Use one kernel for all operations
    fused_all_operations_kernel<<<2048, 1024>>>(output, x_gemm, bias, subtract_param, x_orig);
}
