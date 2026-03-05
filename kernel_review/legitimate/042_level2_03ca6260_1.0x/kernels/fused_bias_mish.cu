#include <cuda_runtime.h>

__device__ __forceinline__ float mish_activation(float x) {
    float exp_val = exp(x);
    float log_val = log1pf(exp_val);
    float tanh_val = tanh(log_val);
    return x * tanh_val;
}

__global__ void fused_bias_mish_mish_kernel(float* output, const float* bias, const float* input) {
    int idx = blockIdx.x * 128 + threadIdx.x; // Each thread processes 4 floats
    int total_elements = 1024 * 8192;

    if (idx * 4 < total_elements) {
        float4 in = *(float4*)(input + idx * 4);
        int col0 = (idx * 4) % 8192;
        int col1 = col0 + 1;
        int col2 = col0 + 2;
        int col3 = col0 + 3;

        float b0 = bias[col0];
        float b1 = bias[col1];
        float b2 = bias[col2];
        float b3 = bias[col3];

        float4 sum;
        sum.x = in.x + b0;
        sum.y = in.y + b1;
        sum.z = in.z + b2;
        sum.w = in.w + b3;

        // Apply mish twice to each element
        sum.x = mish_activation(sum.x);
        sum.x = mish_activation(sum.x);
        sum.y = mish_activation(sum.y);
        sum.y = mish_activation(sum.y);
        sum.z = mish_activation(sum.z);
        sum.z = mish_activation(sum.z);
        sum.w = mish_activation(sum.w);
        sum.w = mish_activation(sum.w);

        *(float4*)(output + idx * 4) = sum;
    }
}

extern "C" void fused_bias_mish_mish_launcher(float* output, const float* bias, const float* input, cudaStream_t stream) {
    int blocks = (1024 * 8192 + 128 * 4 - 1) / (128 * 4);
    fused_bias_mish_mish_kernel<<<blocks, 128, 0, stream>>>(output, bias, input);
}
