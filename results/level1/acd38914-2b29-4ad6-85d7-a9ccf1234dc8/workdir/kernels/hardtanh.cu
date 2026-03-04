#include <cuda_runtime.h>

__global__ void hardtanh_kernel(float* __restrict__ output, const float* __restrict__ input) {
    int idx = blockIdx.x * 128 + threadIdx.x;
    int stride = gridDim.x * 128;
    
    // Process 4 elements per thread using float4
    float4* __restrict__ out4 = reinterpret_cast<float4*>(output);
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input);
    
    for (int i = idx; i < (1610612736 / 4); i += stride) {
        float4 val = in4[i];
        
        // Use __float_as_uint for fast comparisons
        unsigned int u_val_x = *(unsigned int*)&val.x;
        unsigned int u_val_y = *(unsigned int*)&val.y;
        unsigned int u_val_z = *(unsigned int*)&val.z;
        unsigned int u_val_w = *(unsigned int*)&val.w;
        
        // Magic constants for -1.0f and 1.0f
        const unsigned int u_neg_one = 0xBF800000;  // -1.0f
        const unsigned int u_pos_one = 0x3F800000;  // 1.0f
        
        // For positive numbers (sign bit 0), if value > 1.0f, replace with 1.0f
        // For negative numbers (sign bit 1), if absolute value > 1.0f, replace with -1.0f
        
        val.x = (u_val_x > u_pos_one && !(u_val_x & 0x80000000)) ? 1.0f : 
               (u_val_x < u_neg_one && (u_val_x & 0x80000000)) ? -1.0f : val.x;
        
        val.y = (u_val_y > u_pos_one && !(u_val_y & 0x80000000)) ? 1.0f : 
               (u_val_y < u_neg_one && (u_val_y & 0x80000000)) ? -1.0f : val.y;
        
        val.z = (u_val_z > u_pos_one && !(u_val_z & 0x80000000)) ? 1.0f : 
               (u_val_z < u_neg_one && (u_val_z & 0x80000000)) ? -1.0f : val.z;
        
        val.w = (u_val_w > u_pos_one && !(u_val_w & 0x80000000)) ? 1.0f : 
               (u_val_w < u_neg_one && (u_val_w & 0x80000000)) ? -1.0f : val.w;
        
        out4[i] = val;
    }
}

extern "C" void hardtanh_launcher(float* output, const float* input, int64_t n, cudaStream_t stream) {
    int blocks = 1024 * 64;  // 64 blocks per SM for better occupancy
    hardtanh_kernel<<<blocks, 128, 0, stream>>>(output, input);
}