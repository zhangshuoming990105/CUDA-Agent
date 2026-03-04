#include <cuda_runtime.h>

__global__ void adaptive_avg_pool_kernel(float* output, const float* input) {
    int idx = blockIdx.x * 64 + threadIdx.x;
    int batch_size = 10;
    int channels = 1280;
    int h = 7;
    int w = 7;
    
    if (idx < batch_size * channels) {
        int b = idx / channels;
        int c = idx % channels;
        
        float sum = 0.0f;
        for (int i = 0; i < h; i++) {
            for (int j = 0; j < w; j++) {
                int input_idx = b * channels * h * w + c * h * w + i * w + j;
                sum += input[input_idx];
            }
        }
        output[idx * 1 * 1 + 0 * 1 + 0] = sum / (h * w);
    }
}

extern "C" void adaptive_avg_pool_launcher(float* output, const float* input, cudaStream_t stream) {
    int blocks = (10 * 1280 + 64 - 1) / 64;
    adaptive_avg_pool_kernel<<<blocks, 64, 0, stream>>>(output, input);
}