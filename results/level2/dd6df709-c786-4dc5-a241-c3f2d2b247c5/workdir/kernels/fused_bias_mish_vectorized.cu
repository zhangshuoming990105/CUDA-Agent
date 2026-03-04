
#include <cuda_runtime.h>

__device__ __forceinline__ float mish_activation(float x) {
    float exp_val = exp(x);
    float log_val = log1pf(exp_val);
    float tanh_val = tanh(log_val);
    return x * tanh_val;
}

__global__ void fused_bias_mish_vectorized_kernel(float* output, const float* conv_out, const float* bias) {
    int tid = blockIdx.x * 512 + threadIdx.x;
    int total_elements = 528515072;
    
    // Each thread processes 4 elements
    while (tid * 4 < total_elements) {
        int base_idx = tid * 4;
        
        // Read 4 consecutive elements from conv_out
        float4 cv = *reinterpret_cast<const float4*>(conv_out + base_idx);
        
        // Calculate channel index - all 4 elements belong to the same channel
        int elements_per_channel = 254 * 254;  // 64516
        int rem = base_idx % (128 * elements_per_channel);
        int c = rem / elements_per_channel;
        float b_val = bias[c];
        
        // Apply bias to each element
        float vals[4] = {
            cv.x + b_val,
            cv.y + b_val, 
            cv.z + b_val,
            cv.w + b_val
        };
        
        // Apply mish twice to each element
        for (int i = 0; i < 4; i++) {
            vals[i] = mish_activation(vals[i]);
            vals[i] = mish_activation(vals[i]);
        }
        
        // Write the result back as 4 elements
        float4 ov;
        ov.x = vals[0];
        ov.y = vals[1];
        ov.z = vals[2];
        ov.w = vals[3];
        *reinterpret_cast<float4*>(output + base_idx) = ov;
        
        tid += gridDim.x * 512;
    }
}

extern "C" void fused_bias_mish_vectorized_launcher(float* output, const float* conv_out, const float* bias, cudaStream_t stream) {
    // Configure for H20 GPU: 78 SMs * 32 blocks/SM = 2496 blocks
    int blocks = 78 * 32; // 2496 blocks
    fused_bias_mish_vectorized_kernel<<<blocks, 512, 0, stream>>>(output, conv_out, bias);
}
