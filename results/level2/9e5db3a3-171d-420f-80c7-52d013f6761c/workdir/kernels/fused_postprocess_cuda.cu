
#include <cuda_runtime.h>

__global__ void fused_postprocess_kernel(const float* input, float* output) {
    int block_idx = blockIdx.x;
    
    // Each block processes one batch element and one channel
    if (block_idx < 128 * 16) {
        int b = block_idx / 16;
        int c = block_idx % 16;
        
        __shared__ float shared_sum[64];
        
        float sum_val = 0.0f;
        
        int base_input = b * 16 * 31 * 63 * 63 + c * 31 * 63 * 63;
        
        // Calculate number of maxpool elements
        int num_maxpool_elems = 15 * 31 * 31; // 15*31=465, 465*31=14415
        
        // Each thread processes multiple maxpool elements
        for (int m = threadIdx.x; m < num_maxpool_elems; m += 64) {
            int md = m / (31 * 31);
            int rem = m % (31 * 31);
            int mh = rem / 31;
            int mw = rem % 31;
            
            // Calculate linear indices for the 8 elements in the 2x2x2 block
            int idx000 = md * 2 * 63 * 63 + mh * 2 * 63 + mw * 2;
            int idx001 = idx000 + 1;
            int idx010 = idx000 + 63;
            int idx011 = idx010 + 1;
            
            float max_val = input[base_input + idx000];
            max_val = max(max_val, input[base_input + idx001]);
            max_val = max(max_val, input[base_input + idx010]);
            max_val = max(max_val, input[base_input + idx011]);
            
            if (md * 2 + 1 < 31) {
                int idx100 = idx000 + 63 * 63;
                int idx101 = idx100 + 1;
                int idx110 = idx100 + 63;
                int idx111 = idx110 + 1;
                
                max_val = max(max_val, input[base_input + idx100]);
                max_val = max(max_val, input[base_input + idx101]);
                max_val = max(max_val, input[base_input + idx110]);
                max_val = max(max_val, input[base_input + idx111]);
            }
            
            sum_val += max_val;
        }
        
        // Block reduce for sum
        shared_sum[threadIdx.x] = sum_val;
        __syncthreads();
        
        for (int s = 32; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
            }
            __syncthreads();
        }
        
        if (threadIdx.x == 0) {
            float avg_val = shared_sum[0] / 14415.0f; // Fixed count
            avg_val *= 0.5f; // Apply scale
            avg_val = max(0.0f, min(1.0f, avg_val));
            output[block_idx] = avg_val;
        }
    }
}

extern "C" void fused_postprocess_launcher(const float* input, float* output, cudaStream_t stream) {
    int blocks = 128 * 16;
    fused_postprocess_kernel<<<blocks, 64, 0, stream>>>(input, output);
}
