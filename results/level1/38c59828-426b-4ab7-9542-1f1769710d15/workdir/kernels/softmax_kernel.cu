#include <cuda_runtime.h>

__global__ void softmax_kernel(float* output, const float* input) {
    const int threads_per_block = 1024;
    
    int tid = threadIdx.x;
    int block_idx = blockIdx.x;

    int row_base = block_idx * 393216;
    __shared__ float max_val[1024];
    __shared__ float sum_val[1024];

    float local_max = -INFINITY;

    // Step 1: Read input in float4 chunks
    float4* row_base_f4 = reinterpret_cast<float4*>(const_cast<float*>(input + row_base));
    int elements_per_row_f4 = 393216 / 4;

    for (int i = tid; i < elements_per_row_f4; i += threads_per_block) {
        float4 vals = row_base_f4[i];
        local_max = max(local_max, vals.x);
        local_max = max(local_max, vals.y);
        local_max = max(local_max, vals.z);
        local_max = max(local_max, vals.w);
    }
    
    max_val[tid] = local_max;
    __syncthreads();

    // Step 2: Block-wise max reduction
    for (int s = 512; s > 0; s >>= 1) {
        if (tid < s) {
            max_val[tid] = max(max_val[tid], max_val[tid + s]);
        }
        __syncthreads();
    }

    float row_max = max_val[0];
    float local_sum = 0.0f;

    // Step 3: Compute exponential values in float4 chunks
    for (int i = tid; i < elements_per_row_f4; i += threads_per_block) {
        float4 vals = row_base_f4[i];
        local_sum += exp(vals.x - row_max);
        local_sum += exp(vals.y - row_max);
        local_sum += exp(vals.z - row_max);
        local_sum += exp(vals.w - row_max);
    }
    
    sum_val[tid] = local_sum;
    __syncthreads();

    // Step 4: Block-wise sum reduction
    for (int s = 512; s > 0; s >>= 1) {
        if (tid < s) {
            sum_val[tid] += sum_val[tid + s];
        }
        __syncthreads();
    }

    float row_sum = sum_val[0];
    float inv_sum = 1.0f / row_sum;
    float4* output_row_f4 = reinterpret_cast<float4*>(output + row_base);

    // Step 5: Compute softmax values in float4 chunks
    for (int i = tid; i < elements_per_row_f4; i += threads_per_block) {
        float4 vals = row_base_f4[i];
        float4 out_val;
        
        out_val.x = exp(vals.x - row_max) * inv_sum;
        out_val.y = exp(vals.y - row_max) * inv_sum;
        out_val.z = exp(vals.z - row_max) * inv_sum;
        out_val.w = exp(vals.w - row_max) * inv_sum;
        
        output_row_f4[i] = out_val;
    }
}

extern "C" void softmax_launcher(float* output, const float* input, cudaStream_t stream) {
    softmax_kernel<<<4096, 1024, 0, stream>>>(output, input);
}
