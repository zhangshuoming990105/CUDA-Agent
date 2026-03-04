#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_bias_sigmoid_kernel(float* output, const float* input,
                                          const float* bias) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int batch_size = 16384;
    int hidden_size = 4096;
    
    if (tid < batch_size * hidden_size) {
        int col = tid % hidden_size;
        
        float val = input[tid] + bias[col];
        output[tid] = 1.0f / (1.0f + exp(-val));
    }
}

__global__ void fused_bias_logsumexp_kernel(float* output, const float* input,
                                             const float* bias) {
    int block = blockIdx.x;  // each block processes one sample
    int tid = threadIdx.x;
    int batch_size = 16384;
    int output_size = 1024;
    
    __shared__ float shared_max[128];
    __shared__ float shared_sum[128];
    
    if (tid < 128 && block < batch_size) {
        float max_val = -INFINITY;
        float sum_val = 0.0f;
        
        // Step 1: Find max value using parallel reduction
        for (int i = tid; i < output_size; i += 128) {
            float val = input[block * output_size + i] + bias[i];
            if (val > max_val) {
                max_val = val;
            }
        }
        
        shared_max[tid] = max_val;
        __syncthreads();
        
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                shared_max[tid] = max(shared_max[tid], shared_max[tid + s]);
            }
            __syncthreads();
        }
        
        max_val = shared_max[0];
        __syncthreads();
        
        // Step 2: Compute sum of exponentials using parallel reduction
        for (int i = tid; i < output_size; i += 128) {
            float val = input[block * output_size + i] + bias[i];
            sum_val += exp(val - max_val);
        }
        
        shared_sum[tid] = sum_val;
        __syncthreads();
        
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                shared_sum[tid] = shared_sum[tid] + shared_sum[tid + s];
            }
            __syncthreads();
        }
        
        sum_val = shared_sum[0];
        __syncthreads();
        
        // Step 3: Compute log(sum_exp) + max_val
        if (tid == 0) {
            output[block] = max_val + log(sum_val);
        }
    }
}

extern "C" void fused_bias_sigmoid_launcher(float* output, const float* input,
                                             const float* bias) {
    int blocks = (16384 * 4096 + 256 - 1) / 256;
    fused_bias_sigmoid_kernel<<<blocks, 256>>>(output, input, bias);
}

extern "C" void fused_bias_logsumexp_launcher(float* output, const float* input,
                                              const float* bias) {
    int blocks = 16384;
    fused_bias_logsumexp_kernel<<<blocks, 128>>>(output, input, bias);
}