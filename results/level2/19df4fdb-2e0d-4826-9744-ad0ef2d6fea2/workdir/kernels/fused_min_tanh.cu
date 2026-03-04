#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    
    int batch = 128;
    int out_channel = 1;
    int height = 254;
    int width = 254;
    int in_channel = 64;
    
    int output_size = batch * out_channel * height * width;
    
    if (idx < output_size) {
        int b = idx / (height * width);
        int h = (idx % (height * width)) / width;
        int w = idx % width;
        
        float min_val = 1e20f;
        for (int c = 0; c < 64; c++) {
            int input_idx = b * in_channel * height * width + c * height * width + h * width + w;
            min_val = fminf(min_val, input[input_idx]);
        }
        
        float tanh1 = tanhf(min_val);
        float tanh2 = tanhf(tanh1);
        output[idx] = tanh2;
    }
}

extern "C" void fused_min_tanh_launcher(float* output, const float* input, cudaStream_t stream) {
    int output_size = 128 * 1 * 254 * 254;
    int blocks = (output_size + 128 - 1) / 128;
    
    fused_min_tanh_kernel<<<blocks, 128, 0, stream>>>(output, input);
}
