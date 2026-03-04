
#include <cuda_runtime.h>
#include <cmath>

__global__ void rnn_fused_forward_kernel(
    const float* x,      // (seq_len, batch_size, input_size) = (256, 8, 1024)
    const float* h0,     // (batch_size, hidden_size) = (8, 256)
    float* output,       // (seq_len, batch_size, output_size) = (256, 8, 128)
    const float* w_i2h,  // (hidden_size, input_size + hidden_size) = (256, 1280)
    const float* b_i2h,  // (hidden_size) = (256)
    const float* w_h2o,  // (output_size, hidden_size) = (128, 256)
    const float* b_h2o   // (output_size) = (128)
) {
    int idx = blockIdx.x;
    
    // Each block processes one (seq, batch, output) triplet
    int seq = idx / (8 * 128);
    int batch = (idx % (8 * 128)) / 128;
    int out_feature = idx % 128;
    
    __shared__ float hidden_cache[8][256];  // Cache hidden states across threads
    
    // Initialize shared hidden cache from h0
    if (threadIdx.x < 256) {
        for (int b = 0; b < 8; b++) {
            hidden_cache[b][threadIdx.x] = h0[b * 256 + threadIdx.x];
        }
    }
    __syncthreads();
    
    for (int s = 0; s < 256; s++) {
        if (s == seq && threadIdx.x == 0) {
            float hidden_val[256];
            
            // Read hidden state for this batch
            for (int i = 0; i < 256; i++) {
                hidden_val[i] = hidden_cache[batch][i];
            }
            
            // Compute i2h: y = x*w^T + b
            float sum_i2h[256] = {0.0f};
            
            // Input part (input_size = 1024)
            const float* x_seq = x + s * 8 * 1024 + batch * 1024;
            
            for (int i = 0; i < 256; i++) {
                float sum = 0.0f;
                
                // Input features
                for (int k = 0; k < 1024; k++) {
                    sum += x_seq[k] * w_i2h[i * 1280 + k];
                }
                
                // Hidden features
                for (int k = 0; k < 256; k++) {
                    sum += hidden_val[k] * w_i2h[i * 1280 + 1024 + k];
                }
                
                // Add bias
                sum += b_i2h[i];
                
                // Apply tanh
                hidden_val[i] = tanh(sum);
                
                // Update shared cache for next iteration
                hidden_cache[batch][i] = hidden_val[i];
            }
            __syncthreads();
        }
        __syncthreads();
        
        if (s == seq) {
            // Compute h2o: output = hidden*w^T + b
            float sum = 0.0f;
            for (int k = 0; k < 256; k++) {
                sum += hidden_cache[batch][k] * w_h2o[out_feature * 256 + k];
            }
            sum += b_h2o[out_feature];
            
            // Write output
            output[s * 8 * 128 + batch * 128 + out_feature] = sum;
        }
        __syncthreads();
    }
}

extern "C" void rnn_fused_forward_launcher(
    const float* x,
    const float* h0,
    float* output,
    const float* w_i2h,
    const float* b_i2h,
    const float* w_h2o,
    const float* b_h2o,
    cudaStream_t stream
) {
    int blocks = 256 * 8 * 128;  // seq_len * batch_size * output_size
    rnn_fused_forward_kernel<<<blocks, 256, 0, stream>>>(
        x, h0, output, w_i2h, b_i2h, w_h2o, b_h2o
    );
}
