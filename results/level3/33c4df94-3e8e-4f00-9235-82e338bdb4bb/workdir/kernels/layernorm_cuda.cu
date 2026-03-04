#include <cuda_runtime.h>
#include <cmath>

__global__ void layernorm_kernel(float* output, const float* input, const float* weight, const float* bias, 
                                  int batch_size, int seq_len, int dim, float eps) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int total_blocks = batch_size * seq_len;
    
    while (idx < total_blocks) {
        float sum = 0.0f;
        float sum_sq = 0.0f;
        
        int start = idx * dim;
        
        // Calculate mean and variance
        for (int i = 0; i < dim; i++) {
            float val = input[start + i];
            sum += val;
            sum_sq += val * val;
        }
        
        float mean = sum / dim;
        float var = (sum_sq / dim - mean * mean);
        float inv_std = rsqrt(var + eps);
        
        // Normalize, scale, and shift
        for (int i = 0; i < dim; i++) {
            float val = input[start + i];
            float gamma = weight[i];
            float beta = bias[i];
            output[start + i] = gamma * (val - mean) * inv_std + beta;
        }
        
        idx += gridDim.x * 128;
    }
}

extern "C" void layernorm_launcher(float* output, const float* input, const float* weight, const float* bias,
                                    int batch_size, int seq_len, int dim, float eps, cudaStream_t stream) {
    int blocks = (batch_size * seq_len + 128 - 1) / 128;
    layernorm_kernel<<<blocks, 128, 0, stream>>>(output, input, weight, bias, batch_size, seq_len, dim, eps);
}
