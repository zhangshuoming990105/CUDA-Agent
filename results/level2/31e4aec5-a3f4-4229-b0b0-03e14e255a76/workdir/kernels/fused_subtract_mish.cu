// Optimized CUDA kernel that fuses two subtraction operations and mish activation
#include <cuda_runtime.h>

__device__ __forceinline__ float mish_activation(float x) {
    float exp_val = exp(x);
    float log_val = log(exp_val + 1.0f);
    float tanh_val = tanh(log_val);
    return x * tanh_val;
}

__global__ void fused_subtract_mish_kernel(float* output, const float* conv_out, float subtract1, float subtract2, int batch_size, int channels, int height, int width) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elements = batch_size * channels * height * width;

    // Use float4 for vectorized loads
    float4* output4 = reinterpret_cast<float4*>(output);
    const float4* conv_out4 = reinterpret_cast<const float4*>(conv_out);
    int total_elements4 = total_elements / 4;

    while (idx < total_elements4) {
        float4 val = conv_out4[idx];
        val.x -= subtract1 + subtract2;
        val.y -= subtract1 + subtract2;
        val.z -= subtract1 + subtract2;
        val.w -= subtract1 + subtract2;
        
        val.x = mish_activation(val.x);
        val.y = mish_activation(val.y);
        val.z = mish_activation(val.z);
        val.w = mish_activation(val.w);
        
        output4[idx] = val;
        idx += 256 * gridDim.x;
    }
}

extern "C" void fused_subtract_mish_launcher(float* output, const float* conv_out, float subtract1, float subtract2, int batch_size, int channels, int height, int width, cudaStream_t stream) {
    int blocks = (batch_size * channels * height * width + 1024 - 1) / 1024;
    fused_subtract_mish_kernel<<<blocks, 256, 0, stream>>>(output, conv_out, subtract1, subtract2, batch_size, channels, height, width);
}
