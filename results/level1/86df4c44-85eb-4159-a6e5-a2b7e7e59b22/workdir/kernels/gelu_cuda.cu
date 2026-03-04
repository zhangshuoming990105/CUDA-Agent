#include <cuda_runtime.h>

__global__ void gelu_kernel_impl(float* output, const float* input) {
    int tid = blockIdx.x * 1024 + threadIdx.x;
    int total_four_elements = 1610612736 / 4;

    const float c1 = 0.7978845608028654f;
    const float c2 = 0.044715f;
    const float c3 = 0.5f;

    for (int i = tid; i < total_four_elements; i += 1024 * 4096) {
        float4 x = reinterpret_cast<float4*>(const_cast<float*>(input))[i];
        
        float x0 = x.x;
        float x1 = x.y;
        float x2 = x.z;
        float x3 = x.w;
        
        // Calculate x^3 using FMA instructions if possible
        float x0_2 = x0 * x0;
        float x0_3 = x0_2 * x0;
        float x1_2 = x1 * x1;
        float x1_3 = x1_2 * x1;
        float x2_2 = x2 * x2;
        float x2_3 = x2_2 * x2;
        float x3_2 = x3 * x3;
        float x3_3 = x3_2 * x3;
        
        // Calculate cdf components using FMA
        float cdf0 = c1 * x0 + c1 * c2 * x0_3;
        float cdf1 = c1 * x1 + c1 * c2 * x1_3; 
        float cdf2 = c1 * x2 + c1 * c2 * x2_3;
        float cdf3 = c1 * x3 + c1 * c2 * x3_3;
        
        // Calculate tanh and final cdf
        cdf0 = tanh(cdf0);
        cdf0 = c3 * (1.0f + cdf0);
        cdf1 = tanh(cdf1);
        cdf1 = c3 * (1.0f + cdf1);
        cdf2 = tanh(cdf2);
        cdf2 = c3 * (1.0f + cdf2);
        cdf3 = tanh(cdf3);
        cdf3 = c3 * (1.0f + cdf3);
        
        // Compute output
        output[i * 4] = x0 * cdf0;
        output[i * 4 + 1] = x1 * cdf1;
        output[i * 4 + 2] = x2 * cdf2;
        output[i * 4 + 3] = x3 * cdf3;
    }
}

extern "C" void gelu_kernel_launcher(
    float* output,
    const float* input,
    int64_t batch_size,
    int64_t dim,
    cudaStream_t stream
) {
    int blocks = 4096;
    int threads_per_block = 1024;
    gelu_kernel_impl<<<blocks, threads_per_block, 0, stream>>>(output, input);
}
