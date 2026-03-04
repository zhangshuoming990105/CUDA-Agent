#include <cuda_runtime.h>

__global__ void gru_gates_kernel(float* output, const float* x, const float* h_prev, const float* weight_ih, const float* bias_ih, const float* weight_hh, const float* bias_hh, int input_size) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int batch_size = 10;
    int hidden_size = 256;
    
    if (idx < batch_size * hidden_size * 3) {
        int gate_type = idx / (batch_size * hidden_size); // 0: r, 1: z, 2: n
        int batch_idx = (idx % (batch_size * hidden_size)) / hidden_size;
        int feat_idx = idx % hidden_size;
        
        float sum = bias_ih[gate_type * hidden_size + feat_idx] + bias_hh[gate_type * hidden_size + feat_idx];
        
        // Calculate x contribution: weight_ih shape is (3*hidden_size, input_size)
        for (int k = 0; k < input_size; k++) {
            sum += x[batch_idx * input_size + k] * weight_ih[(gate_type * hidden_size + feat_idx) * input_size + k];
        }
        
        // Calculate h_prev contribution: weight_hh shape is (3*hidden_size, hidden_size)
        for (int k = 0; k < hidden_size; k++) {
            sum += h_prev[batch_idx * hidden_size + k] * weight_hh[(gate_type * hidden_size + feat_idx) * hidden_size + k];
        }
        
        output[idx] = sum;
    }
}

extern "C" void gru_gates_launcher(float* output, const float* x, const float* h_prev, const float* weight_ih, const float* bias_ih, const float* weight_hh, const float* bias_hh, int input_size) {
    int batch_size = 10;
    int hidden_size = 256;
    
    dim3 block_dim(256);
    int total_elements = batch_size * hidden_size * 3;
    dim3 grid_dim((total_elements + block_dim.x - 1) / block_dim.x);
    
    gru_gates_kernel<<<grid_dim, block_dim>>>(output, x, h_prev, weight_ih, bias_ih, weight_hh, bias_hh, input_size);
}
