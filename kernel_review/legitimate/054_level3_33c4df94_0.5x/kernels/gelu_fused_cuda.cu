#include <cuda_runtime.h>
#include <cmath>

__global__ void gelu_fused_after_fc_kernel(float* output, const float* input, const float* weight, const float* bias,
                                          int batch_size_seq_len, int in_dim, int out_dim) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elems = batch_size_seq_len * out_dim;
    
    while (idx < total_elems) {
        float val = 0.0f;
        int row = idx / out_dim;
        int col = idx % out_dim;
        
        // This is still naive - need to use cuBLAS for the matrix multiply
        // and only fuse the bias and gelu
        for (int k = 0; k < in_dim; k++) {
            val += input[row * in_dim + k] * weight[col * in_dim + k];
        }
        
        val += bias[col];
        
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608028654f * (val + 0.044715f * val * val * val)));
        output[idx] = val * cdf;
        
        idx += gridDim.x * 256;
    }
}

__global__ void gelu_fused_after_cublas_kernel(float* output, const float* fc_out, int batch_size, int seq_len, int dim) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total_elems = batch_size * seq_len * dim;
    
    while (idx < total_elems) {
        float val = fc_out[idx];
        
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608028654f * (val + 0.044715f * val * val * val)));
        output[idx] = val * cdf;
        
        idx += gridDim.x * 256;
    }
}

extern "C" void gelu_fused_after_cublas_launcher(float* output, const float* fc_out, int batch_size, int seq_len, int dim, cudaStream_t stream) {
    int blocks = (batch_size * seq_len * dim + 256 - 1) / 256;
    gelu_fused_after_cublas_kernel<<<blocks, 256, 0, stream>>>(output, fc_out, batch_size, seq_len, dim);
}
