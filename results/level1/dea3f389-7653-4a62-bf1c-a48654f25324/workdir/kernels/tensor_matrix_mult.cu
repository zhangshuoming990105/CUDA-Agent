#include <cuda_runtime.h>

__global__ void tensor_matrix_mult_kernel(float* output, const float* A, const float* B) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int output_elements = 8 * 256 * 512 * 768;
    
    if (idx < output_elements) {
        int b = idx / (256 * 512 * 768);
        int i_val = (idx % (256 * 512 * 768)) / (512 * 768);
        int j_val = ((idx % (256 * 512 * 768)) % (512 * 768)) / 768;
        int k_val = ((idx % (256 * 512 * 768)) % (512 * 768)) % 768;
        
        float sum = 0.0f;
        for (int l = 0; l < 256; l++) {
            float a_val = A[(b * 256 + i_val) * 512 * 256 + j_val * 256 + l];
            float b_val = B[l * 768 + k_val];
            sum += a_val * b_val;
        }
        output[idx] = sum;
    }
}

extern "C" void tensor_matrix_mult_launcher(float* output, const float* A, const float* B, cudaStream_t stream) {
    int blocks = (8 * 256 * 512 * 768 + 256 - 1) / 256;
    tensor_matrix_mult_kernel<<<blocks, 256, 0, stream>>>(output, A, B);
}
