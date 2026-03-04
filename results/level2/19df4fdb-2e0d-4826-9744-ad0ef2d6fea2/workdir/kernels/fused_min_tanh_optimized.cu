#include <cuda_runtime.h>

__global__ void fused_min_tanh_optimized_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    
    int output_size = 128 * 1 * 254 * 254;
    
    if (idx < output_size) {
        int linear_idx = idx;
        int b = linear_idx / (254 * 254);
        int hw = linear_idx % (254 * 254);
        int h = hw / 254;
        int w = hw % 254;
        
        float min_val = 1e20f;
        int base_input_idx = b * 64 * 254 * 254 + h * 254;
        
        #pragma unroll(64)
        for (int c = 0; c < 64; c++) {
            int input_idx = base_input_idx + c * 254 * 254 + w;
            min_val = fminf(min_val, input[input_idx]);
        }
        
        float tanh1 = tanhf(min_val);
        float tanh2 = tanhf(tanh1);
        output[idx] = tanh2;
    }
}

extern "C" void fused_min_tanh_optimized_launcher(float* output, const float* input, cudaStream_t stream) {
    int output_size = 128 * 1 * 254 * 254;
    int blocks = (output_size + 128 - 1) / 128;
    
    fused_min_tanh_optimized_kernel<<<blocks, 128, 0, stream>>>(output, input);
}
