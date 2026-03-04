#include <cuda_runtime.h>

__global__ void maxpool_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    
    // Input size: N=10, C=64, H=112, W=112
    // Output size: N=10, C=64, H=56, W=56
    // Kernel size: 3x3, stride: 2, padding:1
    
    int output_size = 10 * 64 * 56 * 56;
    
    if (idx < output_size) {
        int n = idx / (64 * 56 * 56);
        int c = (idx % (64 * 56 * 56)) / (56 * 56);
        int oh = (idx % (56 * 56)) / 56;
        int ow = idx % 56;
        
        int ih = oh * 2 - 1; // because stride=2, padding=1, kernel=3: output_h = floor((input_h + 2*p - k)/s + 1) = (112 + 2 - 3)/2 + 1 = 56
        int iw = ow * 2 - 1;
        
        float max_val = -INFINITY;
        
        // Check the 3x3 window
        for (int kh = 0; kh < 3; kh++) {
            int hi = ih + kh;
            if (hi >= 0 && hi < 112) {
                for (int kw = 0; kw < 3; kw++) {
                    int wi = iw + kw;
                    if (wi >= 0 && wi < 112) {
                        int input_idx = n * 64 * 112 * 112 + c * 112 * 112 + hi * 112 + wi;
                        max_val = max(max_val, input[input_idx]);
                    }
                }
            }
        }
        
        output[idx] = max_val;
    }
}

extern "C" void maxpool_launcher(float* output, const float* input, cudaStream_t stream) {
    int blocks = (10 * 64 * 56 * 56 + 256 - 1) / 256;
    maxpool_kernel<<<blocks, 256, 0, stream>>>(output, input);
}
