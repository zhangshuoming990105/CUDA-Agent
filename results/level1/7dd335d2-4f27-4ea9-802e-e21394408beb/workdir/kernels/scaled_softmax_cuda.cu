#include <cuda_runtime.h>
#include <cmath>
#include <cuda_fp16.h>

__global__ void scaled_softmax_kernel(const half* __restrict__ qk, half* __restrict__ output) {
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    
    int elements_per_block = 512; // sequence_length
    
    if (blockIdx.x < 32 * 32 * 512 && threadIdx.x < 512) {
        int block_idx = blockIdx.x;
        
        // block_idx = batch * 32 * 512 + head * 512 + q_pos
        int batch = block_idx / (32 * 512);
        int head = (block_idx % (32 * 512)) / 512;
        int q_pos = block_idx % 512;
        
        // Step 1: Read qk values for this (batch, head, q_pos)
        float qk_vals[512];
        for (int k_pos = 0; k_pos < 512; k_pos++) {
            qk_vals[k_pos] = __half2float(qk[(batch * 32 + head) * 512 * 512 + q_pos * 512 + k_pos]);
        }
        
        // Step 2: Scale by 1/sqrt(1024) = 1/32
        float scaled[512];
        for (int k_pos = 0; k_pos < 512; k_pos++) {
            scaled[k_pos] = qk_vals[k_pos] / 32.0f;
        }
        
        // Step 3: Compute softmax
        float max_val = -INFINITY;
        for (int k_pos = 0; k_pos < 512; k_pos++) {
            if (scaled[k_pos] > max_val) {
                max_val = scaled[k_pos];
            }
        }
        
        float exp_sum = 0.0f;
        for (int k_pos = 0; k_pos < 512; k_pos++) {
            exp_sum += exp(scaled[k_pos] - max_val);
        }
        
        float inv_sum = 1.0f / exp_sum;
        
        for (int k_pos = 0; k_pos < 512; k_pos++) {
            float softmax_val = exp(scaled[k_pos] - max_val) * inv_sum;
            output[(batch * 32 + head) * 512 * 512 + q_pos * 512 + k_pos] = __float2half(softmax_val);
        }
    }
}

extern "C" void scaled_softmax_cuda_forward(const half* qk, half* output) {
    int blocks = 32 * 32 * 512; // batch_size * num_heads * seq_len
    scaled_softmax_kernel<<<blocks, 512>>>(qk, output);
}
