#include <cuda_runtime.h>

// Fused kernel for GRU linear layer: y = x*w^T + b
__global__ void fused_gru_linear_kernel(float* output, const float* input, const float* weight, const float* bias,
                                         int batch_size, int seq_len, int input_size, int output_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < batch_size * seq_len * output_size) {
        int row = idx / output_size;
        int col = idx % output_size;
        
        float sum = 0.0f;
        for (int k = 0; k < input_size; k++) {
            sum += input[row * input_size + k] * weight[col * input_size + k];
        }
        
        output[idx] = sum + bias[col];
    }
}

extern "C" void fused_gru_linear_launcher(float* output, const float* input, const float* weight, const float* bias,
                                          int batch_size, int seq_len, int input_size, int output_size,
                                          cudaStream_t stream) {
    int total_elements = batch_size * seq_len * output_size;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_gru_linear_kernel<<<grid_size, block_size, 0, stream>>>(
        output, input, weight, bias, batch_size, seq_len, input_size, output_size
    );
}