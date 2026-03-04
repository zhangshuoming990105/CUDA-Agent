#include <cuda_runtime.h>

__device__ __forceinline__ float hardswish(float x) {
    return x * min(max(x + 3.0f, 0.0f), 6.0f) / 6.0f;
}

__device__ __forceinline__ float mish(float x) {
    return x * tanh(log1pf(exp(x)));
}

__global__ void fused_postprocess_kernel(const float* input, float* output) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int output_size = 128 * 128 * 63 * 63;
    
    while (idx < output_size) {
        int b = idx / (128 * 63 * 63);
        int c = (idx % (128 * 63 * 63)) / (63 * 63);
        int oh = (idx % (63 * 63)) / 63;
        int ow = idx % 63;
        
        // Calculate input indices for max pooling
        int in_h0 = oh * 2;
        int in_h1 = in_h0 + 1;
        int in_w0 = ow * 2;
        int in_w1 = in_w0 + 1;
        
        float max_val = -INFINITY;
        
        // Get each candidate value, subtract 0.5, apply hardswish, then take max
        float val[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int cnt = 0;
        
        if (in_h0 < 126 && in_w0 < 126) {
            val[cnt] = hardswish(input[b * 128 * 126 * 126 + c * 126 * 126 + in_h0 * 126 + in_w0] - 0.5f);
            cnt++;
        }
        if (in_h0 < 126 && in_w1 < 126) {
            val[cnt] = hardswish(input[b * 128 * 126 * 126 + c * 126 * 126 + in_h0 * 126 + in_w1] - 0.5f);
            cnt++;
        }
        if (in_h1 < 126 && in_w0 < 126) {
            val[cnt] = hardswish(input[b * 128 * 126 * 126 + c * 126 * 126 + in_h1 * 126 + in_w0] - 0.5f);
            cnt++;
        }
        if (in_h1 < 126 && in_w1 < 126) {
            val[cnt] = hardswish(input[b * 128 * 126 * 126 + c * 126 * 126 + in_h1 * 126 + in_w1] - 0.5f);
            cnt++;
        }
        
        // Compute max
        for (int i = 0; i < cnt; i++) {
            max_val = max(max_val, val[i]);
        }
        
        // Apply mish
        float m_val = mish(max_val);
        
        output[idx] = m_val;
        idx += gridDim.x * 128;
    }
}

extern "C" void fused_postprocess_launcher(const float* input, float* output) {
    int blocks = 1024 * 256; // Use more blocks for better occupancy
    fused_postprocess_kernel<<<blocks, 128>>>(input, output);
}
