#include <cuda_runtime.h>
#include <cmath>
#include <cuda_fp16.h>

// Attention kernel for fixed dimensions
__global__ void attention_kernel(const half* __restrict__ Q, 
                                  const half* __restrict__ K, 
                                  const half* __restrict__ V, 
                                  half* __restrict__ output) {
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    
    // Each block processes one output element: (batch_size, num_heads, seq_len, d_k)
    // = 32 * 32 * 512 * 1024 = 32 * 32 = 1024; 1024 * 512 = 524,288; 524,288 * 1024 = 536,870,912
    int output_elements = 32 * 32 * 512 * 1024;
    if (blockIdx.x * 128 + tid < output_elements) {
        int output_idx = blockIdx.x * 128 + tid;
        
        int batch = (output_idx / (1024)) / 512 / 32;
        int head = ((output_idx / (1024)) / 512) % 32;
        int q_pos = (output_idx / 1024) % 512;
        int d_out = output_idx % 1024;
        
        float sum = 0.0f;
        float max_val = -INFINITY;
        
        // Step 1: Compute attention scores for this (batch, head, q_pos)
        float q[1024];
        for (int d = 0; d < 1024; d++) {
            q[d] = __half2float(Q[(batch * 32 + head) * 512 * 1024 + q_pos * 1024 + d]);
        }
        
        // Step 2: Compute Q @ K.transpose / sqrt(1024)
        float attention_scores[512];
        for (int k_pos = 0; k_pos < 512; k_pos++) {
            float dot = 0.0f;
            for (int d = 0; d < 1024; d++) {
                float q_val = q[d];
                float k_val = __half2float(K[(batch * 32 + head) * 512 * 1024 + k_pos * 1024 + d]);
                dot += q_val * k_val;
            }
            attention_scores[k_pos] = dot / 32.0f; // sqrt(1024) = 32
            if (attention_scores[k_pos] > max_val) {
                max_val = attention_scores[k_pos];
            }
        }
        
        // Step 3: Compute softmax
        float exp_sum = 0.0f;
        for (int k_pos = 0; k_pos < 512; k_pos++) {
            exp_sum += exp(attention_scores[k_pos] - max_val);
        }
        
        float softmax_scores[512];
        for (int k_pos = 0; k_pos < 512; k_pos++) {
            softmax_scores[k_pos] = exp(attention_scores[k_pos] - max_val) / exp_sum;
        }
        
        // Step 4: Compute output = softmax @ V
        float out_val = 0.0f;
        for (int k_pos = 0; k_pos < 512; k_pos++) {
            float v_val = __half2float(V[(batch * 32 + head) * 512 * 1024 + k_pos * 1024 + d_out]);
            out_val += softmax_scores[k_pos] * v_val;
        }
        
        output[output_idx] = __float2half(out_val);
    }
}

extern "C" void attention_cuda_forward(const half* Q, const half* K, const half* V, half* output) {
    int blocks = (32 * 32 * 512 * 1024 + 127) / 128;
    attention_kernel<<<blocks, 128>>>(Q, K, V, output);
}
