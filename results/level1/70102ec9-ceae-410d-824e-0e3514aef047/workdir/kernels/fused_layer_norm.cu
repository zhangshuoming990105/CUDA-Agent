#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_layer_norm_kernel(float* output, const float* input, 
                                         const float* gamma, const float* beta) {
    const int thread_idx = threadIdx.x;
    const int block_idx = blockIdx.x;
    const int block_size = 2048;
    
    __shared__ float sum_sh[2048];
    __shared__ float sum_sq_sh[2048];
    
    for (int sample_idx = block_idx; sample_idx < 16; sample_idx += gridDim.x) {
        const int start = sample_idx * 64 * 256 * 256;
        const int elements_to_process = 64 * 256 * 256;
        
        // Step 1: Initialize shared memory
        sum_sh[thread_idx] = 0.0f;
        sum_sq_sh[thread_idx] = 0.0f;
        __syncthreads();
        
        // Step 2: Each thread processes multiple elements with float4
        float sum_val = 0.0f;
        float sum_sq_val = 0.0f;
        float4* input_vec = reinterpret_cast<float4*>(const_cast<float*>(input) + start);
        const int vec_elements = elements_to_process / 4;
        
        for (int i = thread_idx; i < vec_elements / 4; i += block_size) {
            float4 val0 = input_vec[i * 4 + 0];
            float4 val1 = input_vec[i * 4 + 1];
            float4 val2 = input_vec[i * 4 + 2];
            float4 val3 = input_vec[i * 4 + 3];
            
            float vals[16] = {
                val0.x, val0.y, val0.z, val0.w,
                val1.x, val1.y, val1.z, val1.w,
                val2.x, val2.y, val2.z, val2.w,
                val3.x, val3.y, val3.z, val3.w
            };
            
            float sum_part = 0.0f;
            float sum_sq_part = 0.0f;
            for (int j = 0; j < 16; j++) {
                sum_part += vals[j];
                sum_sq_part += vals[j] * vals[j];
            }
            sum_val += sum_part;
            sum_sq_val += sum_sq_part;
        }
        
        // Write to shared memory and reduce
        sum_sh[thread_idx] = sum_val;
        sum_sq_sh[thread_idx] = sum_sq_val;
        __syncthreads();
        
        for (int s = block_size / 2; s > 0; s >>= 1) {
            if (thread_idx < s) {
                sum_sh[thread_idx] += sum_sh[thread_idx + s];
                sum_sq_sh[thread_idx] += sum_sq_sh[thread_idx + s];
            }
            __syncthreads();
        }
        
        float mean = sum_sh[0] / static_cast<float>(elements_to_process);
        float var = (sum_sq_sh[0] / static_cast<float>(elements_to_process)) - mean * mean;
        float inv_std = rsqrt(var + 1e-05f);
        
        __syncthreads();
        
        // Step 3: Normalize each element using vectorized operations
        float4* output_vec = reinterpret_cast<float4*>(output + start);
        float4* gamma_vec = reinterpret_cast<float4*>(const_cast<float*>(gamma));
        float4* beta_vec = reinterpret_cast<float4*>(const_cast<float*>(beta));
        
        for (int i = thread_idx; i < vec_elements; i += block_size) {
            float4 v = input_vec[i];
            float4 g = gamma_vec[i];
            float4 b = beta_vec[i];
            
            output_vec[i].x = (v.x - mean) * inv_std * g.x + b.x;
            output_vec[i].y = (v.y - mean) * inv_std * g.y + b.y;
            output_vec[i].z = (v.z - mean) * inv_std * g.z + b.z;
            output_vec[i].w = (v.w - mean) * inv_std * g.w + b.w;
        }
    }
}

extern "C" void fused_layer_norm_launcher(float* output, const float* input,
                                          const float* gamma, const float* beta,
                                          cudaStream_t stream) {
    fused_layer_norm_kernel<<<16, 2048, 0, stream>>>(output, input, gamma, beta);
}