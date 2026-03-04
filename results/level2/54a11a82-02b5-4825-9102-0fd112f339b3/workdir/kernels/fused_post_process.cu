#include <cuda_runtime.h>

__device__ __forceinline__ float gelu_activation(float x) {
    const float cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
    return x * cdf;
}

// Kernel for computing min over channels for each (batch, height, width)
__global__ void compute_min_over_channels_kernel(const float* conv_out, float* min_out) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = 16 * 256 * 256; // 16 batches * 256 heights * 256 widths
    
    while (idx < total_elements) {
        int batch = idx / (256 * 256);
        int height = (idx % (256 * 256)) / 256;
        int width = (idx % (256 * 256)) % 256;
        
        float min_val = float('inf');
        for (int c = 0; c < 128; c++) {
            int conv_idx = batch * (128 * 256 * 256) + c * (256 * 256) + height * 256 + width;
            float val = conv_out[conv_idx];
            if (val < min_val) {
                min_val = val;
            }
        }
        
        min_out[idx] = min_val;
        idx += gridDim.x * 256;
    }
}

// Kernel for computing sum over heights, applying gelu, and adding bias
__global__ void compute_sum_and_postprocess_kernel(const float* min_out, const float* bias, float* output) {
    __shared__ float sum_vals[256];
    
    int block_idx = blockIdx.x;
    int thread_idx = threadIdx.x;
    
    int batch = block_idx / 256;
    int width = block_idx % 256;
    
    // Initialize shared memory
    if (thread_idx < 256) {
        sum_vals[thread_idx] = 0.0f;
    }
    __syncthreads();
    
    // Each thread processes a subset of heights
    float thread_sum = 0.0f;
    for (int h = thread_idx; h < 256; h += 256) {
        int idx = batch * (256 * 256) + h * 256 + width;
        thread_sum += min_out[idx];
    }
    
    if (thread_idx < 256) {
        sum_vals[thread_idx] = thread_sum;
    }
    __syncthreads();
    
    // Sum reduction
    for (int s = 128; s > 0; s >>= 1) {
        if (thread_idx < s) {
            sum_vals[thread_idx] += sum_vals[thread_idx + s];
        }
        __syncthreads();
    }
    
    if (thread_idx == 0) {
        float sum_val = sum_vals[0];
        float gelu_val = gelu_activation(sum_val);
        float bias_val = *bias;
        output[block_idx] = gelu_val + bias_val;
    }
}

extern "C" void fused_post_process_launcher(const float* conv_out, const float* bias, float* output, cudaStream_t stream) {
    // Step 1: Compute min over channels for each (batch, height, width)
    float* min_out;
    cudaMalloc(&min_out, 16 * 256 * 256 * sizeof(float)); // 16*256*256 = 1048576
    
    int blocks1 = (16 * 256 * 256 + 256 - 1) / 256;
    compute_min_over_channels_kernel<<<blocks1, 256, 0, stream>>>(conv_out, min_out);
    
    // Step 2: Compute sum over heights, apply gelu, add bias
    int blocks2 = 16 * 256; // 16 batches * 256 widths
    compute_sum_and_postprocess_kernel<<<blocks2, 256, 0, stream>>>(min_out, bias, output);
    
    // Clean up
    cudaFree(min_out);
}