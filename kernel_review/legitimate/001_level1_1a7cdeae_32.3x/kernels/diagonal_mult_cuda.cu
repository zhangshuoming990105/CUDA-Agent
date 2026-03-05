#include <cuda_runtime.h>

__global__ void diagonal_mult_kernel(const float* A, const float* B, float* output) {
    int idx = blockIdx.x * 512 + threadIdx.x;
    int total_elements = 4096 * 4096;

    while (idx < total_elements / 4) {
        float4 a_val;
        int row = (idx * 4) / 4096;
        
        // Load B as float4 for more efficient memory access
        float4 b_val = *reinterpret_cast<float4*>(const_cast<float*>(B) + idx * 4);
        
        // Load A[row] and broadcast to all elements of float4
        float a_scalar = A[row];
        float4 res = make_float4(a_scalar * b_val.x, a_scalar * b_val.y,
                                a_scalar * b_val.z, a_scalar * b_val.w);
        
        // Write output as float4
        *reinterpret_cast<float4*>(output + idx * 4) = res;
        
        idx += gridDim.x * 512;
    }
}

extern "C" void diagonal_mult_launcher(const float* A, const float* B, float* output) {
    // 128 blocks per SM * 78 SMs = 9984 blocks
    int blocks = 128 * 78;
    diagonal_mult_kernel<<<blocks, 512>>>(A, B, output);
}
