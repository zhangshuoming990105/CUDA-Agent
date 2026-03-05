#include <cuda_runtime.h>

__global__ void optimized_sum_kernel(const float* input, const float* weight_sum, const float bias_sum, float* output) {
    int idx = blockIdx.x;
    int batch_size = 1024;
    int in_features = 8192;
    
    if (idx < batch_size) {
        float dot = 0.0f;
        
        // Calculate dot product of input[i] with weight_sum
        const float* x = input + idx * in_features;
        for (int k = 0; k < in_features; k++) {
            dot += x[k] * weight_sum[k];
        }
        
        output[idx] = dot + bias_sum;
    }
}

extern "C" void optimized_sum_launcher(const float* input, const float* weight_sum, const float bias_sum, float* output, cudaStream_t stream) {
    optimized_sum_kernel<<<1024, 1, 0, stream>>>(input, weight_sum, bias_sum, output);
}