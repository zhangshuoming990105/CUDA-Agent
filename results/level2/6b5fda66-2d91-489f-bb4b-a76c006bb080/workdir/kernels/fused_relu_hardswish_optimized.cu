#include <cuda_runtime.h>

__global__ void fused_relu_hardswish_optimized_kernel(float* output, const float* input, int batch_size, int channels, int height, int width) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int total_elements = batch_size * channels * height * width;

    // Vectorize using float4 for higher memory bandwidth
    float4* out4 = reinterpret_cast<float4*>(output);
    const float4* in4 = reinterpret_cast<const float4*>(input);
    int total_f4 = total_elements / 4;

    if (tid < total_f4) {
        float4 val = in4[tid];
        
        // ReLU
        val.x = max(val.x, 0.0f);
        val.y = max(val.y, 0.0f);
        val.z = max(val.z, 0.0f);
        val.w = max(val.w, 0.0f);
        
        // HardSwish
        float4 hs;
        hs.x = min(max((val.x + 3.0f)/6.0f, 0.0f), 1.0f);
        hs.y = min(max((val.y + 3.0f)/6.0f, 0.0f), 1.0f);
        hs.z = min(max((val.z + 3.0f)/6.0f, 0.0f), 1.0f);
        hs.w = min(max((val.w + 3.0f)/6.0f, 0.0f), 1.0f);
        
        // Multiply
        output[tid * 4 + 0] = val.x * hs.x;
        output[tid * 4 + 1] = val.y * hs.y;
        output[tid * 4 + 2] = val.z * hs.z;
        output[tid * 4 + 3] = val.w * hs.w;
    }
    
    // Handle remaining elements
    int remaining = total_elements % 4;
    if (remaining > 0 && tid < remaining) {
        int idx = total_f4 * 4 + tid;
        float val = input[idx];
        val = max(val, 0.0f);
        float hs = min(max((val + 3.0f)/6.0f, 0.0f), 1.0f);
        output[idx] = val * hs;
    }
}

extern "C" void fused_relu_hardswish_optimized_launcher(float* output, const float* input, int batch_size, int channels, int height, int width, cudaStream_t stream) {
    int blocks = (batch_size * channels * height * width + 4 * 256 - 1) / (4 * 256);
    fused_relu_hardswish_optimized_kernel<<<blocks, 256, 0, stream>>>(output, input, batch_size, channels, height, width);
}
