#include <cuda_runtime.h>
#include <cmath>

__global__ void logsumexp_activation_kernel(float* output, const float* linear_out) {
    int tid = threadIdx.x;
    int block = blockIdx.x;
    
    if (block < 1024 && tid < 64) { // Fixed batch size and thread block size
        float max_val = -INFINITY;
        float sum = 0.0f;
        
        // Step 1: Find maximum value in the linear output for this sample using reduction
        __shared__ float sh_max[64];
        sh_max[tid] = -INFINITY;
        __syncthreads();
        
        for (int j = tid; j < 8192; j += 64) {
            float val = linear_out[block * 8192 + j];
            if (val > sh_max[tid]) {
                sh_max[tid] = val;
            }
        }
        __syncthreads();
        
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) {
                if (sh_max[tid] < sh_max[tid + s]) {
                    sh_max[tid] = sh_max[tid + s];
                }
            }
            __syncthreads();
        }
        max_val = sh_max[0];
        __syncthreads();
        
        // Step 2: Compute log(sum(exp(val - max_val for all val))) using reduction
        __shared__ float sh_sum[64];
        sh_sum[tid] = 0.0f;
        __syncthreads();
        
        float sum_val = 0.0f;
        for (int j = tid; j < 8192; j += 64) {
            float val = linear_out[block * 8192 + j];
            sum_val += exp(val - max_val);
        }
        sh_sum[tid] = sum_val;
        __syncthreads();
        
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) {
                sh_sum[tid] += sh_sum[tid + s];
            }
            __syncthreads();
        }
        float log_sum = log(sh_sum[0]) + max_val;
        
        __syncthreads();
        
        if (tid == 0) {
            // Step 3: Apply activations: LeakyReLU * 2, GELU * 2
            float x = log_sum;
            
            // First LeakyReLU
            x = x > 0 ? x : 0.01f * x;
            // Second LeakyReLU (same as first since x is now non-negative)
            x = x > 0 ? x : 0.01f * x;
            // First GELU
            float cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
            x = x * cdf;
            // Second GELU
            cdf = 0.5f * (1.0f + erf(x / 1.41421356237309504880f));
            x = x * cdf;
            
            output[block * 1 + 0] = x;
        }
    }
}

extern "C" void logsumexp_activation_launcher(
    float* output,
    const float* linear_out,
    cudaStream_t stream
) {
    // Each block processes one sample, 1024 samples in batch
    logsumexp_activation_kernel<<<1024, 64, 0, stream>>>(
        output, linear_out
    );
}
