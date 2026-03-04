#include <cuda_runtime.h>

__global__ void swish_kernel(float* output, const float* input) {
    int tid = blockIdx.x * 512 + threadIdx.x;
    int total_elements = 4096 * 393216;
    
    // Grid-stride loop to handle all elements
    for (int i = tid; i < total_elements; i += 512 * 10240) {
        float4 x = reinterpret_cast<const float4*>(input)[i / 4];
        
        // Compute sigmoid for each element
        float sig0 = 1.0f / (1.0f + exp(-x.x));
        float sig1 = 1.0f / (1.0f + exp(-x.y));
        float sig2 = 1.0f / (1.0f + exp(-x.z));
        float sig3 = 1.0f / (1.0f + exp(-x.w));
        
        // Compute swish
        float4 out_val;
        out_val.x = x.x * sig0;
        out_val.y = x.y * sig1;
        out_val.z = x.z * sig2;
        out_val.w = x.w * sig3;
        
        // Write output
        reinterpret_cast<float4*>(output)[i / 4] = out_val;
    }
}

extern "C" void swish_kernel_launcher(float* output, const float* input, cudaStream_t stream) {
    int blocks = 10240;  // 10240 blocks per SM? Wait, no - 10240 total blocks
    swish_kernel<<<blocks, 512, 0, stream>>>(output, input);
}
