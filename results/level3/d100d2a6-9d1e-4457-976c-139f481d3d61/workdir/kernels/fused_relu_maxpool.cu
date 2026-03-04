#include <cuda_runtime.h>

__global__ void fused_relu_maxpool_kernel(const float* input, float* output) {
    int idx = blockIdx.x * 64 + threadIdx.x;
    
    // Input shape: (10, 64, 112, 112) after conv1
    // Output shape: (10, 64, 56, 56) after maxpool
    
    if (idx < 10 * 64 * 56 * 56) {
        int batch = idx / (64 * 56 * 56);
        int channel = (idx % (64 * 56 * 56)) / (56 * 56);
        int out_h = (idx % (56 * 56)) / 56;
        int out_w = idx % 56;
        
        // Max pool over 3x3 with stride 2, padding 1
        float max_val = -INFINITY;
        
        for (int kh = 0; kh < 3; kh++) {
            int in_h = out_h * 2 - 1 + kh;
            if (in_h >= 0 && in_h < 112) {
                for (int kw = 0; kw < 3; kw++) {
                    int in_w = out_w * 2 - 1 + kw;
                    if (in_w >= 0 && in_w < 112) {
                        float val = input[batch * 64 * 112 * 112 + channel * 112 * 112 + in_h * 112 + in_w];
                        val = val > 0 ? val : 0.0f; // ReLU
                        if (val > max_val) {
                            max_val = val;
                        }
                    }
                }
            }
        }
        
        output[idx] = max_val;
    }
}

extern "C" void fused_relu_maxpool_launcher(const float* input, float* output, cudaStream_t stream) {
    int total_elements = 10 * 64 * 56 * 56;
    int blocks = (total_elements + 64 - 1) / 64;
    
    fused_relu_maxpool_kernel<<<blocks, 64, 0, stream>>>(input, output);
}