#include <cuda_runtime.h>

__global__ void fused_batchnorm_softmax_kernel(float* output, const float* input,
                                                const float* weight, const float* bias,
                                                const float* running_mean, const float* running_var,
                                                float eps, int batch_size, int channels,
                                                int height, int width) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int elements_per_channel = height * width;
    
    while (idx < batch_size * channels * height * width) {
        int batch = idx / (channels * height * width);
        int channel = (idx % (channels * height * width)) / (height * width);
        int spatial_idx = idx % (height * width);
        
        float x = input[idx];
        float mean = running_mean[channel];
        float var = running_var[channel];
        float gamma = weight[channel];
        float beta = bias[channel];
        
        // Batch norm
        float inv_std = rsqrt(var + eps);
        float normalized = gamma * (x - mean) * inv_std + beta;
        
        // Save normalized value (we'll do softmax in a separate kernel for now)
        output[idx] = normalized;
        
        idx += gridDim.x * 256;
    }
}

__global__ void softmax_last_dim_kernel(float* output, const float* input,
                                        int batch_size, int channels,
                                        int height, int width) {
    int idx = blockIdx.x;  // One block per sample/channel/height
    int block_batch = idx / (channels * height);
    int block_channel = (idx % (channels * height)) / height;
    int block_height = idx % height;
    
    __shared__ float max_val[128];
    __shared__ float sum_val[128];
    
    int tid = threadIdx.x;
    
    // Step 1: Find maximum value in the row
    max_val[tid] = -INFINITY;
    for (int i = tid; i < width; i += 128) {
        int linear_idx = block_batch * channels * height * width + 
                         block_channel * height * width + 
                         block_height * width + i;
        max_val[tid] = max(max_val[tid], input[linear_idx]);
    }
    __syncthreads();
    
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            max_val[tid] = max(max_val[tid], max_val[tid + s]);
        }
        __syncthreads();
    }
    float m = max_val[0];
    __syncthreads();
    
    // Step 2: Compute sum of exponentials
    sum_val[tid] = 0.0f;
    for (int i = tid; i < width; i += 128) {
        int linear_idx = block_batch * channels * height * width + 
                         block_channel * height * width + 
                         block_height * width + i;
        float val = input[linear_idx];
        sum_val[tid] += exp(val - m);
    }
    __syncthreads();
    
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            sum_val[tid] += sum_val[tid + s];
        }
        __syncthreads();
    }
    float sum = sum_val[0];
    float inv_sum = 1.0f / sum;
    __syncthreads();
    
    // Step 3: Compute softmax
    for (int i = tid; i < width; i += 128) {
        int linear_idx = block_batch * channels * height * width + 
                         block_channel * height * width + 
                         block_height * width + i;
        float val = input[linear_idx];
        output[linear_idx] = exp(val - m) * inv_sum;
    }
}

extern "C" void fused_batchnorm_softmax_launcher(float* output, const float* input,
                                                 const float* weight, const float* bias,
                                                 const float* running_mean, const float* running_var,
                                                 float eps, int batch_size, int channels,
                                                 int height, int width) {
    int elements = batch_size * channels * height * width;
    int blocks = (elements + 256 - 1) / 256;
    fused_batchnorm_softmax_kernel<<<blocks, 256>>>(output, input, weight, bias, running_mean, running_var, eps, batch_size, channels, height, width);
    
    int softmax_blocks = batch_size * channels * height;
    softmax_last_dim_kernel<<<softmax_blocks, 128>>>(output, output, batch_size, channels, height, width);
}
