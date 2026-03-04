#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_min_softmax_kernel(float* output, const float* input) {
    int tid = blockIdx.x * 64 + threadIdx.x;
    int total_elements = 128 * 24 * 30 * 30; // Fixed sizes based on problem dimensions
    
    if (tid < 128 * 24 * 30 * 30) { // Output shape: (128, 24, 30, 30)
        int batch = tid / (24 * 30 * 30);
        int channel = (tid % (24 * 30 * 30)) / (30 * 30);
        int h = ((tid % (24 * 30 * 30)) % (30 * 30)) / 30;
        int w = ((tid % (24 * 30 * 30)) % (30 * 30)) % 30;
        
        // Step 1: Find minimum along dim=2 (depth)
        float min_val = input[(batch * 24 + channel) * 22 * 30 * 30 + 0 * 30 * 30 + h * 30 + w];
        for (int d = 1; d < 22; d++) {
            float val = input[(batch * 24 + channel) * 22 * 30 * 30 + d * 30 * 30 + h * 30 + w];
            if (val < min_val) {
                min_val = val;
            }
        }
        
        output[tid] = min_val;
    }
}

__global__ void softmax_kernel(float* output, const float* input) {
    int tid = blockIdx.x * 64 + threadIdx.x;
    int total_elements = 128 * 24 * 30 * 30;
    
    if (tid < 128 * 30 * 30) { // Process each (batch, h, w)
        int batch = tid / (30 * 30);
        int h = (tid % (30 * 30)) / 30;
        int w = (tid % (30 * 30)) % 30;
        
        // Step 1: Find maximum value for stability
        float max_val = input[(batch * 24 + 0) * 30 * 30 + h * 30 + w];
        for (int c = 1; c < 24; c++) {
            float val = input[(batch * 24 + c) * 30 * 30 + h * 30 + w];
            if (val > max_val) {
                max_val = val;
            }
        }
        
        // Step 2: Calculate exponential and sum
        float sum = 0.0f;
        for (int c = 0; c < 24; c++) {
            float val = input[(batch * 24 + c) * 30 * 30 + h * 30 + w];
            sum += exp(val - max_val);
        }
        
        // Step 3: Calculate softmax
        float log_sum = max_val + log(sum);
        for (int c = 0; c < 24; c++) {
            float val = input[(batch * 24 + c) * 30 * 30 + h * 30 + w];
            output[(batch * 24 + c) * 30 * 30 + h * 30 + w] = exp(val - log_sum);
        }
    }
}

extern "C" void fused_min_softmax_launcher(float* output, const float* input, cudaStream_t stream) {
    // First kernel: Fused minimum reduction
    int blocks_min = (128 * 24 * 30 * 30 + 64 - 1) / 64;
    fused_min_softmax_kernel<<<blocks_min, 64, 0, stream>>>(output, input);
    
    // Second kernel: Softmax
    int blocks_softmax = (128 * 30 * 30 + 64 - 1) / 64;
    softmax_kernel<<<blocks_softmax, 64, 0, stream>>>(output, output);
}
