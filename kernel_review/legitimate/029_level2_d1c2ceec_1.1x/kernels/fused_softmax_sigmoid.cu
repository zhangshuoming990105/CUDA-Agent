#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_softmax_sigmoid_kernel(float* output, const float* input, const float* bias) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    
    int batch_size = 16;
    int channels = 64;
    int depth = 32;
    int height = 64;
    int width = 64;
    
    int total_elements = batch_size * depth * height * width;
    
    // Each thread processes 1 spatial element per batch
    if (idx < total_elements) {
        int batch = idx / (depth * height * width);
        int spatial_idx = idx % (depth * height * width);
        
        float max_val = -INFINITY;
        float sum = 0.0f;
        float vals[64];
        
        // Step 1: Read all channel values and compute max using vectorized loads
        const int base_input = batch * channels * depth * height * width + spatial_idx;
        const int channel_step = depth * height * width;
        
        for (int c = 0; c < channels; c++) {
            vals[c] = input[base_input + c * channel_step] + bias[c];
            max_val = max(max_val, vals[c]);
        }
        
        // Step 2: Compute sum of exponentials
        for (int c = 0; c < channels; c++) {
            sum += exp(vals[c] - max_val);
        }
        
        float inv_sum = 1.0f / sum;
        const int base_output = base_input;
        
        // Step 3: Apply softmax and sigmoid
        for (int c = 0; c < channels; c++) {
            float softmax_val = exp(vals[c] - max_val) * inv_sum;
            output[base_output + c * channel_step] = 1.0f / (1.0f + exp(-softmax_val));
        }
    }
}

extern "C" void fused_softmax_sigmoid_launcher(float* output, const float* input, const float* bias) {
    int blocks = (16 * 32 * 64 * 64 + 128 - 1) / 128;
    fused_softmax_sigmoid_kernel<<<blocks, 128>>>(output, input, bias);
}
