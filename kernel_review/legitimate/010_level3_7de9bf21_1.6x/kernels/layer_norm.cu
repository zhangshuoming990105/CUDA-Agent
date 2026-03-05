#include <cuda_runtime.h>

__global__ void fused_layer_norm_kernel(const float* input, const float* weight, const float* bias, float* output, int seq_len, int batch_size) {
    int tid = blockIdx.x * 128 + threadIdx.x;
    
    if (tid < seq_len * batch_size) {
        int start = tid * 128;
        float mean = 0.0f;
        
        // Calculate mean
        for (int i = 0; i < 128; i++) {
            mean += input[start + i];
        }
        mean /= 128.0f;
        
        // Calculate variance
        float var = 0.0f;
        for (int i = 0; i < 128; i++) {
            float diff = input[start + i] - mean;
            var += diff * diff;
        }
        var /= 128.0f;
        float inv_std = rsqrt(var + 1e-05f);
        
        // Normalize and apply linear transformation
        for (int i = 0; i < 128; i++) {
            float val = input[start + i];
            float normalized_val = (val - mean) * inv_std * weight[i] + bias[i];
            output[start + i] = normalized_val;
        }
    }
}

extern "C" void fused_layer_norm_launcher(const float* input, const float* weight, const float* bias, float* output) {
    int seq_len = 16384;
    int batch_size = 2;
    
    int blocks = (seq_len * batch_size + 127) / 128;
    fused_layer_norm_kernel<<<blocks, 128>>>(input, weight, bias, output, seq_len, batch_size);
}
