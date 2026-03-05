#include <cuda_runtime.h>

__global__ void fused_bias_clamp_div_optimized_kernel(float* output, const float* conv_out, const float* bias, float min_val, float divisor) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int64_t output_elements = 16LL * 128LL * 47LL * 95LL * 95LL;

    while (idx < output_elements) {
        float val = conv_out[idx];
        int rem = idx % (128 * 47 * 95 * 95);  // Removed LL for faster calculation
        int c = rem / (47 * 95 * 95);
        output[idx] = max(val + bias[c], min_val) / divisor;
        idx += 128LL * 1024LL * 200LL;  // More threads for better utilization
    }
}

extern "C" void fused_bias_clamp_div_optimized_launcher(float* output, const float* conv_out, const float* bias, float min_val, float divisor, cudaStream_t stream) {
    fused_bias_clamp_div_optimized_kernel<<<1024 * 200, 128, 0, stream>>>(
        output, conv_out, bias, min_val, divisor
    );
}
